import json
from pathlib import Path


class EvaluationDataset:
    def __init__(self, dataset_path="data/evaluation/ragas_dataset.json"):
        self.dataset_path = Path(dataset_path)

    def load_dataset(self):
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path.resolve()}")

        with self.dataset_path.open("r", encoding="utf-8") as file:
            dataset = json.load(file)

        if not isinstance(dataset, list) or not dataset:
            raise ValueError("Dataset must be a non-empty JSON list.")

        required_fields = {"question", "ground_truth"}

        for index, item in enumerate(dataset):
            if not isinstance(item, dict):
                raise ValueError(f"Entry {index} must be an object.")

            missing = required_fields - item.keys()
            if missing:
                raise ValueError(f"Entry {index} is missing fields: {missing}")

            for field in required_fields:
                if not isinstance(item[field], str) or not item[field].strip():
                    raise ValueError(f"Entry {index} has an empty or invalid {field}.")

        print(f"Loaded {len(dataset)} evaluation questions.")
        return dataset
