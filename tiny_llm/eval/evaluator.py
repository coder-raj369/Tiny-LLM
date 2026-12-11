"""
Evaluation utilities for Tiny LLM.
Computes metrics and generates evaluation reports.
"""

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tiny_llm.logging_config import EVAL_LOGGER
from tiny_llm.constants import PROCESSED_DATA_DIR


class Evaluator:
    """Evaluator for model performance."""
    
    def __init__(self, model: nn.Module, device: str = "cpu"):
        """
        Initialize evaluator.
        
        Args:
            model: Model to evaluate
            device: Device to use
        """
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    @torch.no_grad()
    def compute_loss_and_perplexity(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Compute loss and perplexity on a dataset.
        
        Args:
            dataloader: Data loader to evaluate on
        
        Returns:
            (loss, perplexity)
        """
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            logits = self.model(input_ids)
            loss = self.criterion(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        perplexity = math.exp(avg_loss)
        
        return avg_loss, perplexity
    
    @torch.no_grad()
    def generate_sample_predictions(
        self,
        tokenizer,
        test_prompts: List[str],
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 40,
    ) -> List[Dict]:
        """Generate an answer per prompt; returns [{"prompt", "generated"}], answer text only."""
        samples = []
        for prompt in test_prompts:
            prompt_ids = [tokenizer.special_tokens["<bos>"]] + tokenizer.encode(prompt)
            token_ids = torch.tensor([prompt_ids], dtype=torch.long).to(self.device)
            try:
                generated_ids = self.model.generate(
                    token_ids,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    eos_token_id=tokenizer.special_tokens["<eos>"],
                )
            except Exception as e:
                EVAL_LOGGER.warning(f"Generation failed for prompt '{prompt}': {e}")
                continue
            new_ids = generated_ids[0, len(prompt_ids) :].tolist()
            samples.append({"prompt": prompt, "generated": tokenizer.decode(new_ids)})
        return samples

    def generate_report(
        self,
        test_dataloader: DataLoader,
        tokenizer,
        test_prompts: Optional[List[str]] = None,
        output_path: str = "eval/eval_report.json",
    ) -> Dict:
        """
        Generate comprehensive evaluation report.
        
        Args:
            test_dataloader: Test set data loader
            tokenizer: Tokenizer instance
            test_prompts: Optional list of prompts for sample generation
            output_path: Path to save report
        
        Returns:
            Evaluation report dictionary
        """
        EVAL_LOGGER.info("Generating evaluation report...")
        
        # Compute metrics
        test_loss, test_perplexity = self.compute_loss_and_perplexity(test_dataloader)
        
        report = {
            "test_loss": test_loss,
            "test_perplexity": test_perplexity,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        
        # Generate samples
        if test_prompts:
            samples = self.generate_sample_predictions(tokenizer, test_prompts)
            report["sample_predictions"] = samples
        
        # Save report
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        
        EVAL_LOGGER.info(f"Evaluation report saved to {output_path}")
        EVAL_LOGGER.info(f"Test Loss: {test_loss:.4f}")
        EVAL_LOGGER.info(f"Test Perplexity: {test_perplexity:.4f}")
        
        return report


def semantic_similarity(references: List[str], hypotheses: List[str]) -> Optional[float]:
    """Mean cosine similarity of sentence embeddings (all-MiniLM-L6-v2), if installed."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        EVAL_LOGGER.warning("sentence-transformers not installed; skipping semantic similarity")
        return None
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    ref = encoder.encode(references, convert_to_tensor=True, normalize_embeddings=True)
    hyp = encoder.encode(hypotheses, convert_to_tensor=True, normalize_embeddings=True)
    return float((ref * hyp).sum(dim=1).mean())


def baseline_answers(model_name: str, prompts: List[str], max_tokens: int) -> Optional[List[str]]:
    """Zero-shot answers from a pretrained Hugging Face causal LM (e.g. distilgpt2), if installed."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        EVAL_LOGGER.warning("transformers not installed; skipping the baseline comparison")
        return None
    tok = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name).eval()
    answers = []
    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            out = lm.generate(
                ids,
                max_new_tokens=max_tokens,
                do_sample=True,
                top_k=40,
                pad_token_id=tok.eos_token_id,
            )
        answers.append(tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip())
    return answers


def answer_metrics(references: List[str], answers: List[str], similarity: bool) -> Dict:
    from tiny_llm.eval.metrics import corpus_bleu, token_f1

    metrics = {
        "bleu": corpus_bleu(references, answers),
        "token_f1": sum(map(token_f1, references, answers)) / max(len(answers), 1),
    }
    if similarity:
        metrics["semantic_similarity"] = semantic_similarity(references, answers)
    return metrics


RUBRIC_FIELDS = ["question", "reference", "generated", "source"]


def write_rubric_sheet(rows: List[Dict], rubric: List[str], path: Path) -> None:
    """CSV for hand scoring: fill each rubric column with 1-5."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUBRIC_FIELDS + list(rubric))
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r.get(k, "") for k in RUBRIC_FIELDS}, "reference": r.get("answer", r.get("reference", ""))})


def score_rubric_sheet(path: Path, rubric: List[str], correct_threshold: int = 4) -> Dict:
    """Average each rubric column; an answer counts as correct if correctness >= threshold."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if all(r.get(c, "").strip() for c in rubric)]
    if not rows:
        raise ValueError(f"No fully scored rows in {path}")
    summary: Dict = {"scored_rows": len(rows)}
    for col in rubric:
        summary[f"mean_{col}"] = sum(float(r[col]) for r in rows) / len(rows)
    if "correctness" in rubric:
        correct = sum(float(r["correctness"]) >= correct_threshold for r in rows)
        summary["correct_rate"] = correct / len(rows)
    return summary


def main() -> None:
    """Evaluate the published checkpoint on the test split: `python -m tiny_llm.eval.evaluator`."""
    import argparse

    from tiny_llm.config import load_config
    from tiny_llm.constants import CHECKPOINT_DIR
    from tiny_llm.data.loader import TinyLLMDataset
    from tiny_llm.inference import ModelLoader

    parser = argparse.ArgumentParser(description="Evaluate Tiny LLM on the test split")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "best_model.pt"))
    parser.add_argument("--tokenizer", default=str(CHECKPOINT_DIR / "tokenizer.json"))
    parser.add_argument("--output", default="eval/eval_report.json")
    parser.add_argument("--num-generate", type=int, default=200, help="Test questions to answer")
    parser.add_argument("--no-baseline", action="store_true", help="Skip the baseline model")
    parser.add_argument("--score-rubric", metavar="CSV", help="Summarise a hand-scored sheet")
    args = parser.parse_args()
    config = load_config(args.config)
    ev = config.evaluation

    if args.score_rubric:
        print(json.dumps(score_rubric_sheet(Path(args.score_rubric), list(ev.rubric)), indent=2))
        return

    torch.manual_seed(config.training.seed)
    model, tokenizer = ModelLoader(args.checkpoint, args.tokenizer, config.model).load()
    test_path = Path(config.data.processed_dir) / "test.jsonl"
    dataset = TinyLLMDataset(str(test_path), tokenizer, config.model.context_length)
    loader = DataLoader(dataset, batch_size=config.training.batch_size)
    evaluator = Evaluator(model)
    test_loss, test_ppl = evaluator.compute_loss_and_perplexity(loader)

    rows = dataset.samples[: args.num_generate]
    prompts = [f"Q: {r['question']}\nA:" for r in rows]
    references = [r["answer"] for r in rows]
    inf = config.inference
    samples = evaluator.generate_sample_predictions(
        tokenizer, prompts, inf.max_tokens, inf.temperature, inf.top_k
    )
    answers = [s["generated"] for s in samples]

    report: Dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": args.checkpoint,
        "num_test_examples": len(dataset),
        "test_loss": test_loss,
        "test_perplexity": test_ppl,
        "num_generated": len(answers),
        "generation": {"max_tokens": inf.max_tokens, "temperature": inf.temperature},
        "tiny_llm": answer_metrics(references, answers, ev.compute_semantic_similarity),
    }
    if ev.compare_to_baseline and not args.no_baseline:
        base = baseline_answers(ev.baseline_model, prompts, inf.max_tokens)
        if base is not None:
            report["baseline"] = {
                "model": ev.baseline_model,
                **answer_metrics(references, base, ev.compute_semantic_similarity),
            }

    for row, answer in zip(rows, answers):
        row["generated"] = answer
    report["sample_predictions"] = [
        {"question": r["question"], "reference": r["answer"], "generated": r["generated"]}
        for r in rows[:5]
    ]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    rubric_path = out.with_name("rubric_sheet.csv")
    write_rubric_sheet(rows[: ev.qualitative_sample_size], list(ev.rubric), rubric_path)
    EVAL_LOGGER.info(f"Report: {out}; hand-scoring sheet: {rubric_path}")
    EVAL_LOGGER.info(json.dumps({k: report[k] for k in ("tiny_llm", "test_perplexity")}))


if __name__ == "__main__":
    main()
