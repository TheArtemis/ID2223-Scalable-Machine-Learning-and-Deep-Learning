"""Load the original in-domain CLINC150 splits and label IDs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "data_full.json"
DATA_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
SPLIT_SIZES = {"train": 15_000, "val": 3_000, "test": 4_500}
NUM_LABELS = 150


def parse_splits(content: bytes) -> dict[str, list[list[str]]]:
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("CLINC150 data must be a JSON object keyed by split.")

    splits: dict[str, list[list[str]]] = {}
    train_labels: set[str] = set()
    for split, expected_size in SPLIT_SIZES.items():
        rows = data.get(split)
        if not isinstance(rows, list) or len(rows) != expected_size:
            raise ValueError(f"Expected {expected_size:,} samples in CLINC150 {split}.")

        labels: set[str] = set()
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError(f"Invalid text/label pair in CLINC150 {split}.")
            text, label = row
            if not isinstance(text, str) or not isinstance(label, str) or label in {"", "oos"}:
                raise ValueError(f"Invalid in-domain sample in CLINC150 {split}.")
            labels.add(label)

        if len(labels) != NUM_LABELS:
            raise ValueError(f"Expected {NUM_LABELS} in-domain labels in CLINC150 {split}.")
        if split == "train":
            train_labels = labels
        elif labels != train_labels:
            raise ValueError(f"CLINC150 {split} labels differ from the training labels.")
        splits[split] = rows

    return splits


def read_splits() -> dict[str, list[list[str]]]:
    try:
        content = DATA_PATH.read_bytes()
    except FileNotFoundError:
        with urlopen(DATA_URL, timeout=30) as response:
            content = response.read()
        splits = parse_splits(content)

        # Publish only a fully downloaded and validated cache file.
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=DATA_PATH.parent) as temp_dir:
            download = Path(temp_dir) / DATA_PATH.name
            download.write_bytes(content)
            download.replace(DATA_PATH)
        return splits

    return parse_splits(content)


def load_data(split: str) -> pd.DataFrame:
    """Return sample IDs, original text, and intent labels for train, val, or test."""
    if split not in SPLIT_SIZES:
        raise ValueError(f"Unknown split {split!r}. Expected train, val, or test.")

    rows = read_splits()[split]
    return pd.DataFrame(
        ((f"{split}-{index:05d}", text, label) for index, (text, label) in enumerate(rows)),
        columns=["sample_id", "text", "label"],
    )


def load_label_mapping() -> dict[str, int]:
    """Map sorted training intent labels to zero-based class IDs."""
    labels = sorted({row[1] for row in read_splits()["train"]})
    return {label: class_id for class_id, label in enumerate(labels)}


if __name__ == "__main__":
    for split_name, rows in read_splits().items():
        print(f"{split_name}: {len(rows):,} samples, {NUM_LABELS} classes")
