from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class MultiQueryRetriever:

    def __init__(self, llm, retriever, num_queries=4):

        self.llm = llm
        self.retriever = retriever
        self.num_queries = num_queries

        self.prompt = ChatPromptTemplate.from_template("""
            You are an AI search assistant.

            Generate {num_queries} alternative search queries
            for the user's original question.

            Each query should explore a different wording
            or perspective while preserving the original intent.

            Do not answer the question.

            Return only one query per line.

            Original question:
            {question}
            """)

        self.query_chain = self.prompt | self.llm | StrOutputParser()

    def generate_queries(self, question):

        response = self.query_chain.invoke(
            {
                "question": question,
                "num_queries": self.num_queries,
            }
        )

        generated_queries = [
            query.strip().lstrip("0123456789.-) ").strip()
            for query in response.splitlines()
            if query.strip()
        ]

        # Keep original query.
        all_queries = [question] + generated_queries

        # Remove duplicates while preserving order.
        unique_queries = list(dict.fromkeys(all_queries))

        return unique_queries

    def retrieve(self, question, k=4):

        queries = self.generate_queries(question)

        print("\n--- MULTI-QUERY RETRIEVAL ---")

        all_results = []

        for query in queries:

            print(f"\nSearching: {query}")

            results = self.retriever.retrieve(
                query=query,
                k=k,
            )

            all_results.extend(results)

        # Deduplicate using document content and metadata.
        unique_results = []
        seen = set()

        for result in all_results:

            document = result["document"]

            key = (
                document.page_content,
                document.metadata.get("document_id"),
                document.metadata.get("start_index"),
            )

            if key not in seen:
                seen.add(key)
                unique_results.append(result)

        print("\nGenerated queries:", len(queries))
        print("Unique retrieved documents:", len(unique_results))

        return unique_results
