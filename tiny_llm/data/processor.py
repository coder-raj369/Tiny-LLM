"""
Data processing utilities for Tiny LLM.
Handles data cleaning, splitting, and preparation.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from tiny_llm.logging_config import DATA_LOGGER


def prepare_demo_dataset(
    output_dir: str | Path = "data/processed",
    seed: int = 42,
    num_examples: int = 200,
) -> Dict[str, Path]:
    """Create a small demo quantum-computing Q&A dataset and split it into train/val/test."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    question_templates = [
        "What is a qubit in quantum computing?",
        "How does superposition differ from classical bits?",
        "What is quantum entanglement and why is it important?",
        "Explain the idea of quantum interference in simple terms.",
        "What is the purpose of a quantum gate?",
        "How does a quantum circuit differ from a classical circuit?",
        "What is a Hadamard gate used for?",
        "Why is measurement in quantum computing probabilistic?",
        "What is the difference between a pure state and a mixed state?",
        "How is amplitudes related to measurement probabilities?",
        "What is the role of phase in quantum algorithms?",
        "Why are quantum computers useful for specific optimization problems?",
        "What is the no-cloning theorem?",
        "How does decoherence affect quantum computations?",
        "What is a quantum oracle in algorithm design?",
    ]

    answer_templates = [
        "A qubit is the basic unit of quantum information. Unlike a classical bit, it can exist in a superposition of states before measurement.",
        "Superposition means a quantum system can be in a combination of basis states at once. Measurement collapses this distribution to one outcome according to probability amplitudes.",
        "Quantum entanglement links the states of multiple qubits so that their outcomes are correlated even when separated. It is a key resource in quantum communication and algorithms.",
        "Quantum interference lets probability amplitudes add or cancel, which is the basis of many quantum algorithms such as Grover and QAOA.",
        "A quantum gate is a unitary operation that rotates or transforms the state of qubits, analogous to a logic gate in classical computing.",
        "Quantum circuits sequence gates and measurements, while classical circuits operate with deterministic bit values and logic.",
        "The Hadamard gate creates superposition by mapping |0> to (|0> + |1>)/sqrt(2) and |1> to (|0> - |1>)/sqrt(2).",
        "Measurement in quantum computing yields a probabilistic outcome because the state is described by amplitudes, and the act of measurement projects onto a basis state.",
        "A pure state is described by a single state vector, while a mixed state represents classical uncertainty over several pure states and is described by a density matrix.",
        "The squared magnitudes of probability amplitudes give measurement probabilities, so phase differences can significantly affect interference patterns.",
        "Phase encodes relative sign or angle information between basis states, and quantum algorithms can exploit this to amplify desired outcomes.",
        "Quantum computers are especially compelling for problems with structured search, simulation, and optimization aspects where quantum parallelism and interference provide an advantage.",
        "The no-cloning theorem states that an arbitrary unknown quantum state cannot be copied exactly, which is crucial for secure communication and algorithm design.",
        "Decoherence causes unwanted interaction with the environment, destroying phase coherence and limiting reliable computation on noisy hardware.",
        "A quantum oracle is a black-box subroutine that encodes a problem as a reversible unitary transformation, often used in search and decision algorithms.",
    ]

    rng = random.Random(seed)
    examples: List[Dict[str, str]] = []
    for idx in range(num_examples):
        question = question_templates[idx % len(question_templates)]
        answer = answer_templates[idx % len(answer_templates)]
        if idx % 7 == 0:
            question = f"{question} Explain in a concise way."
        if idx % 11 == 0:
            answer = f"{answer} In practice, this matters because quantum algorithms exploit amplitude interference and state correlations."
        examples.append({"question": question, "answer": answer})

    examples, _ = DataProcessor.remove_duplicates(examples)
    rng.shuffle(examples)
    train_count = int(len(examples) * 0.7)
    val_count = int(len(examples) * 0.15)

    splits = {
        "train": examples[:train_count],
        "val": examples[train_count : train_count + val_count],
        "test": examples[train_count + val_count :],
    }

    created: Dict[str, Path] = {}
    for split_name, rows in splits.items():
        path = output_path / f"{split_name}.jsonl"
        DataProcessor.save_qa_pairs(rows, str(path))
        created[split_name] = path

    DATA_LOGGER.info("Prepared demo dataset %s with splits=%s", output_path, sorted(created))
    return created


class DataProcessor:
    """Process and prepare data for training."""

    def __init__(self, seed: int = 42):
        """Initialize processor with random seed."""
        self.seed = seed
        random.seed(seed)

    @staticmethod
    def load_qa_pairs(filepath: str) -> List[Dict[str, str]]:
        """
        Load Q&A pairs from JSONL file.

        Expected format: {"question": "...", "answer": "..."}
        """
        pairs = []
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        with open(filepath, "r") as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line)
                    if "question" in data and "answer" in data:
                        pairs.append(data)
                except json.JSONDecodeError as e:
                    DATA_LOGGER.warning(f"Line {line_num}: Could not parse JSON: {e}")

        DATA_LOGGER.info(f"Loaded {len(pairs)} Q&A pairs from {filepath}")
        return pairs

    @staticmethod
    def filter_invalid_pairs(
        pairs: List[Dict[str, str]],
        min_length: int = 5,
        max_question_length: int = 256,
        max_answer_length: int = 512,
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """
        Filter out invalid Q&A pairs.

        Returns:
            (valid_pairs, invalid_pairs)
        """
        valid = []
        invalid = []

        for pair in pairs:
            q = pair.get("question", "").strip()
            a = pair.get("answer", "").strip()

            reasons = []

            if len(q) < min_length:
                reasons.append(f"Q too short ({len(q)} < {min_length})")
            if len(a) < min_length:
                reasons.append(f"A too short ({len(a)} < {min_length})")
            if len(q) > max_question_length:
                reasons.append(f"Q too long ({len(q)} > {max_question_length})")
            if len(a) > max_answer_length:
                reasons.append(f"A too long ({len(a)} > {max_answer_length})")

            if reasons:
                pair["invalid_reasons"] = "; ".join(reasons)
                invalid.append(pair)
            else:
                valid.append(pair)

        DATA_LOGGER.info(f"Valid: {len(valid)}, Invalid: {len(invalid)}")
        return valid, invalid

    @staticmethod
    def remove_duplicates(pairs: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], int]:
        """
        Remove duplicate Q&A pairs.

        Returns:
            (unique_pairs, num_duplicates_removed)
        """
        seen = set()
        unique = []
        duplicates = 0

        for pair in pairs:
            key = (pair["question"].lower(), pair["answer"].lower())
            if key not in seen:
                seen.add(key)
                unique.append(pair)
            else:
                duplicates += 1

        DATA_LOGGER.info(f"Removed {duplicates} duplicate pairs. Remaining: {len(unique)}")
        return unique, duplicates

    @staticmethod
    def split_data(
        pairs: List[Dict[str, str]],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        Split data into train/val/test.

        Args:
            pairs: List of Q&A pairs
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            test_ratio: Fraction for testing
            seed: Random seed for reproducibility

        Returns:
            (train_pairs, val_pairs, test_pairs)
        """
        random.seed(seed)
        random.shuffle(pairs)

        n = len(pairs)
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)

        train = pairs[:train_size]
        val = pairs[train_size : train_size + val_size]
        test = pairs[train_size + val_size :]

        DATA_LOGGER.info(
            f"Split: train={len(train)} ({100*len(train)/n:.1f}%), "
            f"val={len(val)} ({100*len(val)/n:.1f}%), "
            f"test={len(test)} ({100*len(test)/n:.1f}%)"
        )

        return train, val, test

    @staticmethod
    def save_qa_pairs(pairs: List[Dict[str, str]], output_path: str):
        """Save Q&A pairs to JSONL file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            for pair in pairs:
                f.write(json.dumps(pair) + "\n")

        DATA_LOGGER.info(f"Saved {len(pairs)} pairs to {output_path}")

    @staticmethod
    def compute_statistics(pairs: List[Dict[str, str]]) -> Dict:
        """Compute statistics on Q&A pairs."""
        q_lengths = [len(p["question"].split()) for p in pairs]
        a_lengths = [len(p["answer"].split()) for p in pairs]

        stats = {
            "num_pairs": len(pairs),
            "avg_question_words": sum(q_lengths) / len(q_lengths) if q_lengths else 0,
            "max_question_words": max(q_lengths) if q_lengths else 0,
            "min_question_words": min(q_lengths) if q_lengths else 0,
            "avg_answer_words": sum(a_lengths) / len(a_lengths) if a_lengths else 0,
            "max_answer_words": max(a_lengths) if a_lengths else 0,
            "min_answer_words": min(a_lengths) if a_lengths else 0,
        }

        return stats

    @staticmethod
    def print_statistics(pairs: List[Dict[str, str]], name: str = "Data"):
        """Print statistics on Q&A pairs."""
        stats = DataProcessor.compute_statistics(pairs)

        DATA_LOGGER.info(f"\n{name} Statistics:")
        DATA_LOGGER.info(f"  Pairs: {stats['num_pairs']}")
        DATA_LOGGER.info(
            f"  Question words: avg={stats['avg_question_words']:.1f}, "
            f"min={stats['min_question_words']}, max={stats['max_question_words']}"
        )
        DATA_LOGGER.info(
            f"  Answer words: avg={stats['avg_answer_words']:.1f}, "
            f"min={stats['min_answer_words']}, max={stats['max_answer_words']}"
        )

        return stats


def process_raw_pairs(
    raw_path: str | Path,
    output_dir: str | Path = "data/processed",
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, Path]:
    """Filter, dedupe and split raw Q&A pairs (JSONL) into train/val/test files."""
    pairs = DataProcessor.load_qa_pairs(str(raw_path))
    pairs, _ = DataProcessor.filter_invalid_pairs(
        pairs, min_length=10, max_question_length=300, max_answer_length=1000
    )
    pairs, _ = DataProcessor.remove_duplicates(pairs)
    splits = DataProcessor.split_data(pairs, train_ratio, val_ratio, test_ratio, seed=seed)
    created = {}
    for name, rows in zip(["train", "val", "test"], splits):
        created[name] = Path(output_dir) / f"{name}.jsonl"
        DataProcessor.save_qa_pairs(rows, str(created[name]))
    return created


def main() -> None:
    """Process data/raw/qa_pairs.jsonl if it exists (make data-download), else write demo data."""
    from tiny_llm.config import load_config
    from tiny_llm.constants import RAW_DATA_DIR

    cfg = load_config()
    raw = RAW_DATA_DIR / "qa_pairs.jsonl"
    if raw.exists():
        d = cfg.data
        process_raw_pairs(
            raw, d.processed_dir, cfg.training.seed, d.train_ratio, d.val_ratio, d.test_ratio
        )
    else:
        DATA_LOGGER.warning(f"{raw} not found (run `make data-download`); writing demo data")
        prepare_demo_dataset(cfg.data.processed_dir, seed=cfg.training.seed)


if __name__ == "__main__":
    main()
