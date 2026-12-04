from evaluation.dataset import EvaluationDataset
from evaluation.ragas_evaluator import RAGASEvaluator

dataset = EvaluationDataset().load_dataset()

sample = {
    "question": dataset[0]["question"],
    "answer": "Machine learning is a field of artificial intelligence in which computer systems learn patterns from data and use those patterns to make predictions or decisions.",
    "contexts": [
        "Machine Learning (ML) is a field of artificial intelligence in which computer systems learn patterns from data and use those patterns to make predictions or decisions."
    ],
    "ground_truth": dataset[0]["ground_truth"],
}

evaluator = RAGASEvaluator()
result = evaluator.evaluate([sample])

print("\nEvaluation result:")
print(result.to_pandas().to_string(index=False))