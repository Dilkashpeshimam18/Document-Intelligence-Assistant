from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from langchain_openai import ChatOpenAI


class RAGASEvaluator:
    def __init__(self, model_name="gpt-4.1-mini"):
        # This model acts as the evaluation judge.
        # It scores your RAG system; it is not your RAG answer generator.
        self.judge_llm = ChatOpenAI(
            model=model_name,
            temperature=0,
        )

        self.metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ]

    def evaluate(self, samples):
        if not samples:
            raise ValueError("No evaluation samples were provided.")

        ragas_samples = []

        for item in samples:
            ragas_samples.append(
                SingleTurnSample(
                    user_input=item["question"],
                    response=item["answer"],
                    retrieved_contexts=item["contexts"],
                    reference=item["ground_truth"],
                )
            )

        dataset = EvaluationDataset(samples=ragas_samples)

        result = evaluate(
            dataset=dataset,
            metrics=self.metrics,
            llm=self.judge_llm,
            show_progress=True,
        )

        return result
