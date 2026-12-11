import json

from tiny_llm.data.processor import prepare_demo_dataset


def test_prepare_demo_dataset_creates_valid_splits(tmp_path):
    output_dir = tmp_path / "processed"

    prepare_demo_dataset(output_dir, seed=7, num_examples=30)

    for split in ["train", "val", "test"]:
        path = output_dir / f"{split}.jsonl"
        assert path.exists(), f"Missing {split} split"

        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) > 0
        for row in rows:
            assert {"question", "answer"}.issubset(row)
            assert row["question"].strip()
            assert row["answer"].strip()
