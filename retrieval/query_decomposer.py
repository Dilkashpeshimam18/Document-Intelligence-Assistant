from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


class QueryDecomposer:

    def __init__(
        self,
        model_name="gpt-4.1-mini",
        max_subqueries=3,
    ):

        self.max_subqueries = max_subqueries
        self.model_name = model_name

        # Lazy initialization:
        # The LLM is created only when a complex query needs decomposition.
        self.llm = None
        self.chain = None

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are a query decomposition assistant.

                    Analyze the user's question.

                    If the question is simple and requires one retrieval,
                    return it unchanged.

                    If it contains multiple information requirements,
                    divide it into at most {max_subqueries} independent,
                    self-contained search questions.

                    Preserve the original intent.

                    Return only the questions, one per line.
                    Do not include numbering or explanations.
                    """,
                ),
                ("human", "{question}"),
            ]
        )

    def _is_simple_query(self, question):
        """
        Identify straightforward questions that do not
        require query decomposition.
        """

        question_lower = question.lower().strip()

        complexity_indicators = [
            "compare",
            "difference between",
            "differences between",
            "versus",
            " vs ",
            " and ",
            "as well as",
            "including",
            "along with",
            "relationship between",
            "advantages and disadvantages",
            "pros and cons",
            "step by step",
            "multiple",
        ]

        if any(indicator in question_lower for indicator in complexity_indicators):
            return False

        return True

    def _initialize_llm(self):
        """
        Initialize the LLM only when decomposition is required.
        """

        if self.chain is None:

            self.llm = ChatOpenAI(
                model=self.model_name,
                temperature=0,
            )

            self.chain = self.prompt | self.llm

    def decompose(self, question):
        """
        Decompose complex questions into independent subqueries.

        Simple questions bypass the LLM entirely.
        """

        # Step 1: Skip LLM for simple questions.
        if self._is_simple_query(question):
            return [question]

        try:

            # Step 2: Initialize LLM only for complex questions.
            self._initialize_llm()

            response = self.chain.invoke(
                {
                    "question": question,
                    "max_subqueries": self.max_subqueries,
                }
            )

            response_text = response.content.strip()

            # Step 3: Extract individual queries.
            queries = [
                line.strip().lstrip("0123456789.-) ")
                for line in response_text.splitlines()
                if line.strip()
            ]

            # Step 4: Remove duplicate queries.
            queries = list(dict.fromkeys(queries))

            # Step 5: Fallback if the LLM returns nothing.
            if not queries:
                return [question]

            # Step 6: Respect maximum subquery limit.
            return queries[: self.max_subqueries]

        except Exception as error:

            print(f"Query decomposition failed: {error}")

            return [question]
