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


def test_dataset_labels_are_next_tokens(tmp_path):
    from tiny_llm.data.loader import TinyLLMDataset
    from tiny_llm.models import BPETokenizer

    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"question": "what is a qubit", "answer": "a two level system"}))
    tokenizer = BPETokenizer(vocab_size=100)
    tokenizer.train(["what is a qubit", "a two level system"], num_merges=20)

    item = TinyLLMDataset(str(path), tokenizer, context_length=32)[0]
    ids, labels = item["input_ids"], item["labels"]
    n = len(TinyLLMDataset(str(path), tokenizer, context_length=32).token_ids[0])

    assert labels[: n - 1].tolist() == ids[1:n].tolist()  # shifted by one
    assert (labels[n - 1 :] == -100).all()  # nothing to predict after <eos>, padding ignored
