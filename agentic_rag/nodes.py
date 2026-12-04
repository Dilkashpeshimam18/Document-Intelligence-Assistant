from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate


class RelevanceGrade(BaseModel):
    relevant: bool = Field(
        description="Whether the document contains information useful for answering the question."
    )


class AnswerGrade(BaseModel):
    supported: bool = Field(
        description="Whether the answer is supported by the provided documents."
    )


class AgenticRAGNodes:

    def __init__(
        self,
        hybrid_retriever,
        reranker,
        rag_generator,
        max_retries=2,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.rag_generator = rag_generator
        self.max_retries = max_retries

        self.relevance_grader = self.rag_generator.llm.with_structured_output(
            RelevanceGrade
        )

        self.answer_grader = self.rag_generator.llm.with_structured_output(AnswerGrade)

        self.relevance_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You grade retrieved documents for a RAG system.

Determine whether the document contains information useful
for answering the user's question.

Return relevant=true only when the document provides useful evidence.
Do not use outside knowledge.""",
                ),
                (
                    "human",
                    """Question:
{question}

Document:
{document}""",
                ),
            ]
        )

        self.answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a strict answer verification system.

Check whether the answer is supported by the supplied context.
Do not use external knowledge.

Return supported=true only when the answer is grounded
in the supplied context.""",
                ),
                (
                    "human",
                    """Question:
{question}

Context:
{context}

Answer:
{answer}""",
                ),
            ]
        )

    def retrieve(self, state):
        question = state.get("rewritten_question") or state["question"]

        print("\n--- RETRIEVAL NODE ---")
        print("Question:", question)

        retrieved_results = self.hybrid_retriever.retrieve(
            query=question,
            k=4,
        )

        reranked_results = self.reranker.rerank(
            query=question,
            retrieved_results=retrieved_results,
            top_n=4,
        )

        documents = [result["document"] for result in reranked_results]

        print("Retrieved documents:", len(documents))

        return {
            "documents": documents,
            "retry_count": state.get("retry_count", 0),
        }

    def grade_documents(self, state):
        print("\n--- DOCUMENT GRADING NODE ---")

        question = state.get("rewritten_question") or state["question"]
        documents = state.get("documents", [])

        relevant_documents = []

        grading_chain = self.relevance_prompt | self.relevance_grader

        for document in documents:
            grade = grading_chain.invoke(
                {
                    "question": question,
                    "document": document.page_content,
                }
            )

            if grade.relevant:
                relevant_documents.append(document)

        is_relevant = len(relevant_documents) > 0

        print("Relevant documents:", len(relevant_documents))
        print("Documents relevant:", is_relevant)

        return {
            "documents": relevant_documents,
            "documents_relevant": is_relevant,
        }

    def rewrite_question(self, state):
        print("\n--- QUESTION REWRITING NODE ---")

        question = state.get("rewritten_question") or state["question"]

        rewritten = self.rag_generator.rewrite_question(
            question=question,
            chat_history=None,
        )

        # If the question rewriter returns the original question,
        # use a specific standalone rewriting instruction.
        if rewritten.strip().lower() == question.strip().lower():
            rewrite_prompt = ChatPromptTemplate.from_template(
                """Rewrite this search query to make it more precise
                for document retrieval. Preserve its original intent.
                Return only the rewritten question.

                Query: {question}"""
            )

            rewrite_chain = rewrite_prompt | self.rag_generator.llm
            rewritten = rewrite_chain.invoke({"question": question}).content

        retry_count = state.get("retry_count", 0) + 1

        print("Rewritten question:", rewritten)
        print("Retry:", retry_count)

        return {
            "rewritten_question": rewritten.strip(),
            "retry_count": retry_count,
        }

    def generate(self, state):
        print("\n--- GENERATION NODE ---")

        question = state.get("rewritten_question") or state["question"]
        documents = state.get("documents", [])

        # RAGGenerator expects reranked result dictionaries.
        reranked_results = [
            {
                "document": document,
                "rerank_score": 0,
            }
            for document in documents
        ]

        result = self.rag_generator.generate_answer(
            query=question,
            reranked_results=reranked_results,
        )

        print("Answer generated.")

        return {
            "generation": result["answer"],
        }

    def grade_answer(self, state):
        print("\n--- ANSWER GRADING NODE ---")

        question = state.get("rewritten_question") or state["question"]
        documents = state.get("documents", [])
        answer = state.get("generation", "")

        context = "\n\n".join(document.page_content for document in documents)

        grading_chain = self.answer_prompt | self.answer_grader

        grade = grading_chain.invoke(
            {
                "question": question,
                "context": context,
                "answer": answer,
            }
        )

        print("Answer supported:", grade.supported)

        return {
            "answer_supported": grade.supported,
        }
