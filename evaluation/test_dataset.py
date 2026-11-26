from evaluation.dataset import EvaluationDataset

dataset_loader = EvaluationDataset()

dataset = dataset_loader.load_dataset()

for index, item in enumerate(dataset, start=1):
    print(f"\nQuestion {index}: {item['question']}")
    print(f"Ground Truth: {item['ground_truth']}")
