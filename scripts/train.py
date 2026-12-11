#!/usr/bin/env python
"""
Sample training script for Tiny LLM.
This demonstrates how to train the model end-to-end.

Usage:
    python scripts/train.py [--config config.yaml]

Make sure you have prepared training data in:
    data/processed/train.jsonl
    data/processed/val.jsonl
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # run from a clone without `pip install -e .`

from tiny_llm.config import load_config
from tiny_llm.constants import CHECKPOINT_DIR
from tiny_llm.data import create_data_loaders, prepare_demo_dataset
from tiny_llm.eval import Evaluator
from tiny_llm.logging_config import TRAIN_LOGGER
from tiny_llm.models import BPETokenizer, Transformer
from tiny_llm.training import Trainer
from tiny_llm.training.tracking import log_run


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train Tiny LLM")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--device", help="cpu, cuda or mps (default: training.device in config)")
    parser.add_argument("--name", default="", help="Label for this run in the results summary")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a config value, e.g. --set model.num_layers=2 (repeatable)",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Don't copy this run's best model to checkpoints/ (keep the served model)",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        section, field = key.split(".", 1)
        if not hasattr(getattr(config, section), field):
            parser.error(f"unknown config key: {key}")
        setattr(getattr(config, section), field, yaml.safe_load(value))
    TRAIN_LOGGER.info(f"Loaded config from {args.config}")
    TRAIN_LOGGER.info(f"Model: {config.model.num_layers} layers, {config.model.embedding_dim} dims")
    TRAIN_LOGGER.info(
        f"Training: {config.training.epochs} epochs, lr={config.training.learning_rate}"
    )

    args.device = args.device or config.training.device

    # Determine device
    if args.device == "mps" and torch.backends.mps.is_available():
        device = "mps"
        TRAIN_LOGGER.info("Using Apple Silicon (MPS)")
    elif args.device == "cuda" and torch.cuda.is_available():
        device = "cuda"
        TRAIN_LOGGER.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        TRAIN_LOGGER.info("Using CPU")

    train_path = Path(config.data.processed_dir) / "train.jsonl"
    val_path = Path(config.data.processed_dir) / "val.jsonl"
    test_path = Path(config.data.processed_dir) / "test.jsonl"

    if not train_path.exists() or not val_path.exists() or not test_path.exists():
        TRAIN_LOGGER.warning("Processed data files not found; generating a demo quantum dataset.")
        prepare_demo_dataset(config.data.processed_dir, seed=config.training.seed)

    if not train_path.exists() or not val_path.exists() or not test_path.exists():
        TRAIN_LOGGER.error("Data files still not available after generation")
        return

    # Initialize tokenizer
    TRAIN_LOGGER.info("Initializing tokenizer...")
    tokenizer = BPETokenizer(vocab_size=config.model.vocab_size)

    # Tokenizer sees the training split only, so val/test stay unseen
    texts = []
    with open(train_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                texts.extend([row.get("question", ""), row.get("answer", "")])

    tokenizer.train(texts, num_merges=config.model.vocab_size)  # stops when the vocab is full
    TRAIN_LOGGER.info(f"Tokenizer vocab size: {tokenizer.get_vocab_size()}")

    # Create data loaders
    TRAIN_LOGGER.info("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        str(train_path),
        str(val_path),
        str(test_path),
        tokenizer,
        batch_size=config.training.batch_size,
        context_length=config.model.context_length,
    )

    TRAIN_LOGGER.info(f"Train batches: {len(train_loader)}")
    TRAIN_LOGGER.info(f"Val batches: {len(val_loader)}")

    # Initialize model
    TRAIN_LOGGER.info("Initializing model...")
    model = Transformer(
        vocab_size=config.model.vocab_size,
        embedding_dim=config.model.embedding_dim,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        context_length=config.model.context_length,
        dropout=config.model.dropout,
    )

    model_info = model.get_model_info()
    TRAIN_LOGGER.info(f"Model parameters: {model_info['total_parameters_millions']:.2f}M")

    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config.training,
        device=device,
        log_every=config.experiment_tracking.log_metrics_every,
        model_config=asdict(config.model),
    )

    # Train
    results = trainer.train()

    tokenizer.save(str(trainer.checkpoint_dir / "tokenizer.json"))

    # Test perplexity of the best (not the last) epoch
    best = torch.load(results["best_checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    _, test_ppl = Evaluator(model, device=device).compute_loss_and_perplexity(test_loader)
    results["test_perplexity"] = test_ppl
    TRAIN_LOGGER.info(f"Test perplexity (best epoch): {test_ppl:.2f}")

    log_run(results, config, trainer.train_losses, trainer.val_losses, args.name, test_ppl)

    if not args.no_publish:
        # Where the API and `make eval` look by default
        shutil.copy(trainer.checkpoint_dir / "tokenizer.json", CHECKPOINT_DIR / "tokenizer.json")
        shutil.copy(results["best_checkpoint"], CHECKPOINT_DIR / "best_model.pt")
        TRAIN_LOGGER.info(f"Published best checkpoint and tokenizer to {CHECKPOINT_DIR}")

    TRAIN_LOGGER.info("Training complete!")
    TRAIN_LOGGER.info(f"Results: {json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()
