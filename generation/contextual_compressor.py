import re

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document


class ContextualCompressor:

    def __init__(
        self,
        model_name="gpt-4.1-mini",
        min_compressed_chars=30,
        max_documents=2,
    ):

        self.min_compressed_chars = min_compressed_chars
        self.max_documents = max_documents

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0,
        )

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are a strict retrieval context extraction system.

                    Your task is to extract relevant evidence from the supplied
                    document that can help answer the user's question.

                    STRICT EXTRACTION RULES:

                    1. Extract only information explicitly present in the
                       original document.
                    2. Do not use external or pretrained knowledge.
                    3. Do not introduce new facts, examples, explanations,
                       assumptions or conclusions.
                    4. Preserve all relevant facts needed to answer the question.
                    5. Preserve important conditions, qualifications,
                       relationships and technical terminology.
                    6. Preserve numerical values, names and technical details
                       exactly as stated.
                    7. Do not change the meaning of the original statements.
                    8. Prefer relevant original sentences over rewritten summaries.
                    9. If multiple passages contain relevant information,
                       preserve all of them.
                    10. Do not remove information necessary to answer
                        different parts of a multi-part question.
                    11. If no relevant evidence exists, return exactly:
                        NOT_RELEVANT

                    Return only the extracted evidence.
                    Do not answer the user's question.
                    Do not add headings, commentary or explanations.
                    """,
                ),
                (
                    "human",
                    """
                    Question:
                    {question}

                    Original document:
                    {context}

                    Extracted evidence:
                    """,
                ),
            ]
        )

        self.chain = self.prompt | self.llm

        # Common words that do not contribute much to lexical relevance.
        self.stop_words = {
            "what",
            "when",
            "where",
            "which",
            "who",
            "why",
            "how",
            "is",
            "are",
            "was",
            "were",
            "the",
            "a",
            "an",
            "and",
            "or",
            "of",
            "in",
            "on",
            "to",
            "for",
            "with",
            "by",
            "does",
            "do",
            "did",
            "explain",
            "describe",
            "define",
            "tell",
            "me",
            "about",
            "can",
            "could",
            "would",
            "should",
            "including",
            "between",
            "from",
            "that",
            "this",
            "their",
            "its",
            "they",
            "it",
        }

    def _get_keywords(self, text):
        """
        Extract meaningful keywords from text.
        """

        words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

        return {word for word in words if len(word) > 2 and word not in self.stop_words}

    def _is_lexically_relevant(self, query, document):
        """
        Conservative keyword overlap check.

        Documents with no matching keywords are rejected.
        Documents with matching keywords are retained.
        """

        query_keywords = self._get_keywords(query)
        document_keywords = self._get_keywords(document)

        if not query_keywords:
            return True

        matching_keywords = query_keywords.intersection(document_keywords)

        return len(matching_keywords) > 0

    def compress(self, query, retrieved_results):

        compressed_results = []

        # Step 1: Limit the number of candidate documents.
        results_to_compress = retrieved_results[: self.max_documents]

        # Step 2: Apply lightweight relevance filtering.
        relevant_results = []

        for result in results_to_compress:

            document = result["document"]

            if self._is_lexically_relevant(
                query,
                document.page_content,
            ):
                relevant_results.append(result)

        # Step 3: Compress only relevant candidates.
        for result in relevant_results:

            document = result["document"]

            try:

                response = self.chain.invoke(
                    {
                        "question": query,
                        "context": document.page_content,
                    }
                )

                compressed_text = response.content.strip()

                if not isinstance(compressed_text, str) or not compressed_text:
                    compressed_results.append(result)
                    continue

                if compressed_text == "NOT_RELEVANT":
                    continue

                if len(compressed_text) < self.min_compressed_chars:
                    continue

                compressed_document = Document(
                    page_content=compressed_text,
                    metadata=document.metadata.copy(),
                )

                compressed_result = result.copy()
                compressed_result["document"] = compressed_document

                compressed_results.append(compressed_result)

            except Exception as error:

                print(f"Compression failed: {error}")

                compressed_results.append(result)

        return compressed_results
