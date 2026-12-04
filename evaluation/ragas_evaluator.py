from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from ragas.run_config import RunConfig
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


class RAGASEvaluator:
    def __init__(self, model_name="gpt-4.1-mini"):
        # Evaluation judge model
        self.judge_llm = ChatOpenAI(
            model=model_name,
            temperature=0,
            timeout=120,
            max_retries=3,
        )

        # Keep the existing compatible metric API
        self.metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ]

        # Controlled evaluation concurrency
        self.run_config = RunConfig(
            timeout=180,
            max_retries=3,
            max_wait=30,
            max_workers=2,
            log_tenacity=True,
        )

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
            run_config=self.run_config,
            raise_exceptions=True,
            show_progress=True,
            batch_size=2,
        )

        return result
