"""
Experiment tracking: every run is appended to experiments/results_summary.csv (ranked by
validation loss), and also logged to MLflow when backend is "mlflow" and mlflow is installed.
"""

import csv
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from tiny_llm.config import Config
from tiny_llm.constants import EXPERIMENTS_DIR, PROJECT_ROOT
from tiny_llm.logging_config import TRAIN_LOGGER

SUMMARY_FIELDS = [
    "run_id",
    "name",
    "git_commit",
    "num_layers",
    "embedding_dim",
    "num_heads",
    "learning_rate",
    "epochs_trained",
    "best_val_loss",
    "best_val_perplexity",
    "test_perplexity",
    "minutes",
]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_summary(row: Dict, path: Path = EXPERIMENTS_DIR / "results_summary.csv") -> None:
    """Add one run and rewrite the file sorted by best validation loss (best first)."""
    rows: List[Dict] = []
    if path.exists():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    rows.append({k: row.get(k, "") for k in SUMMARY_FIELDS})
    rows.sort(key=lambda r: float(r["best_val_loss"] or "inf"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def log_run(
    results: Dict,
    config: Config,
    train_losses: List[float],
    val_losses: List[float],
    name: str = "",
    test_perplexity: Optional[float] = None,
) -> None:
    """Record a finished training run in the CSV summary and, if configured, MLflow."""
    row = {
        "run_id": results["run_id"],
        "name": name,
        "git_commit": git_commit(),
        "num_layers": config.model.num_layers,
        "embedding_dim": config.model.embedding_dim,
        "num_heads": config.model.num_heads,
        "learning_rate": config.training.learning_rate,
        "epochs_trained": results["epochs_trained"],
        "best_val_loss": round(results["best_val_loss"], 4),
        "best_val_perplexity": round(math.exp(results["best_val_loss"]), 2),
        "test_perplexity": "" if test_perplexity is None else round(test_perplexity, 2),
        "minutes": round(results["elapsed_time_seconds"] / 60, 2),
    }
    append_summary(row)
    TRAIN_LOGGER.info(f"Run added to {EXPERIMENTS_DIR / 'results_summary.csv'}")

    tracking = config.experiment_tracking
    if tracking.backend != "mlflow":
        return
    try:
        import mlflow
    except ImportError:
        TRAIN_LOGGER.warning("backend is mlflow but mlflow is not installed; CSV summary only")
        return
    mlflow.set_tracking_uri(tracking.tracking_uri)
    mlflow.set_experiment(tracking.experiment_name)
    with mlflow.start_run(run_name=name or results["run_id"]):
        cfg = config.to_dict()
        for section in ("model", "training"):
            mlflow.log_params({f"{section}.{k}": v for k, v in cfg[section].items()})
        mlflow.set_tag("git_commit", row["git_commit"])
        for step, (tr, va) in enumerate(zip(train_losses, val_losses)):
            mlflow.log_metrics({"train_loss": tr, "val_loss": va}, step=step)
        mlflow.log_metrics({"best_val_loss": results["best_val_loss"]})
        if test_perplexity is not None:
            mlflow.log_metric("test_perplexity", test_perplexity)
