from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class RAGGenerator:

    def __init__(self, model_name="gpt-4.1-mini", temperature=0):

        # Initialize LLM
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)

        # 1. Main answer prompt

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
            You are a strict document-grounded AI assistant.

            Your task is to answer the user's question using only
            the information explicitly supported by the provided context.

            STRICT GROUNDING RULES:

            1. Use only facts explicitly stated or directly supported
               by the retrieved context.
            2. Do not use pretrained knowledge or external knowledge
               to add information.
            3. Do not add explanations, examples, technical details,
               causes, effects, or conclusions that are not supported
               by the context.
            4. Do not expand a source statement with plausible
               information that the source does not establish.
            5. Preserve important conditions, qualifications,
               relationships and technical terminology.
            6. If the context only partially answers the question,
               answer the supported part and clearly identify
               what information is missing.
            7. If the context does not contain the answer, say:
               "The provided documents do not contain enough
               information to answer this question."
            8. Cite factual claims using the exact source labels,
               such as [Source 1].
            9. Never invent or modify source labels.
            10. Prefer concise and accurate answers over lengthy
                explanations containing unsupported claims.

            Before responding, check that every factual statement
            in your answer is supported by the context.
            """,
                ),
                (
                    "human",
                    """
            Context:
            {context}

            User question:
            {question}

            Answer:
            """,
                ),
            ]
        )

        # 2. Main answer chain
        self.chain = self.prompt | self.llm | StrOutputParser()

        # 3. Verification prompt
        self.verification_prompt = ChatPromptTemplate.from_template("""
        You are a strict factual verification system.

        Your task is to determine whether the answer is supported
        by the provided context.

        CONTEXT:
        {context}

        QUESTION:
        {question}

        GENERATED ANSWER:
        {answer}

        Instructions:
        1. Check every factual claim in the generated answer.
        2. Determine whether the context supports those claims.
        3. Do not use your external knowledge.
        4. If even one important factual claim is unsupported, classify the answer as UNSUPPORTED.
        5. If the context is insufficient, classify it as UNSUPPORTED.

        Return ONLY one of these exact labels:
        SUPPORTED
        UNSUPPORTED
        """)

        # 4. Verification chain
        self.verification_chain = (
            self.verification_prompt | self.llm | StrOutputParser()
        )

        # 5. Question rewriting prompt
        self.question_rewrite_prompt = ChatPromptTemplate.from_template("""
        You are a question rewriting assistant.

        Your task is to convert the user's latest question
        into a standalone question using the conversation history.

        Rules:
        1. Resolve references such as "it", "that", "they", and "its".
        2. Preserve the original meaning of the question.
        3. Do not answer the question.
        4. If the question is already standalone, keep it unchanged.
        5. Return only the rewritten question.

        Conversation history:
        {chat_history}

        Latest user question:
        {question}

        Standalone question:
        """)

        # 6. Question rewriting chain
        self.question_rewriter_chain = (
            self.question_rewrite_prompt | self.llm | StrOutputParser()
        )

    def build_context(self, reranked_results, max_chunks=6, max_context_chars=12000):
        """
        Prepare relevant, unique chunks for the LLM.
        """

        sorted_results = sorted(
            reranked_results, key=lambda item: item.get("rerank_score", 0), reverse=True
        )

        context_parts = []
        sources = []
        seen_chunks = set()
        current_length = 0

        for result in sorted_results:

            document = result["document"]
            content = document.page_content.strip()
            metadata = document.metadata

            if not content:
                continue

            # Remove duplicate chunks
            if content in seen_chunks:
                continue

            # Limit number of chunks
            if len(sources) >= max_chunks:
                break

            source_number = len(sources) + 1
            source_label = f"[Source {source_number}]"

            file_name = metadata.get("file_name", "Unknown")
            page = metadata.get("page", metadata.get("page_number", "Unknown"))

            formatted_chunk = (
                f"{source_label}\n"
                f"File: {file_name}\n"
                f"Page: {page}\n"
                f"Content:\n{content}\n"
            )

            # Enforce context character limit
            separator_length = 2 if context_parts else 0

            if (
                current_length + separator_length + len(formatted_chunk)
                > max_context_chars
            ):
                continue

            context_parts.append(formatted_chunk)
            seen_chunks.add(content)

            current_length += separator_length + len(formatted_chunk)

            sources.append(
                {
                    "source": source_label,
                    "file_name": file_name,
                    "page": page,
                    "rerank_score": result.get("rerank_score"),
                    "content": content,
                }
            )

        context = "\n\n".join(context_parts)

        return context, sources

    def validate_citations(self, answer, sources):
        """
        Validate whether cited source labels actually exist.
        """
        import re

        cited_numbers = set(
            re.findall(
                r"\[Source\s+(\d+)\]",
                answer,
                flags=re.IGNORECASE,
            )
        )

        valid_sources = {source["source"] for source in sources}
        cited_labels = {f"[Source {number}]" for number in cited_numbers}

        invalid_citations = cited_labels - valid_sources
        unused_sources = valid_sources - cited_labels

        return {
            "is_valid": len(invalid_citations) == 0,
            "has_citations": len(cited_labels) > 0,
            "cited_sources": sorted(cited_labels),
            "invalid_citations": sorted(invalid_citations),
            "unused_sources": sorted(unused_sources),
        }

    def verify_answer(self, query, answer, context):
        """
        Check whether the generated answer is supported by context.
        """

        verification_result = self.verification_chain.invoke(
            {"question": query, "answer": answer, "context": context}
        )

        verdict = verification_result.strip().upper()

        if verdict == "SUPPORTED":
            return {"is_supported": True, "verification_status": "SUPPORTED"}

        return {"is_supported": False, "verification_status": "UNSUPPORTED"}

    def generate_answer(self, query, reranked_results):

        # Step 1: Build context
        context, sources = self.build_context(reranked_results)

        if not context:
            return {
                "answer": "I could not find relevant information in the documents.",
                "sources": [],
                "citation_validation": {"is_valid": True, "has_citations": False},
                "answer_verification": {
                    "is_supported": False,
                    "verification_status": "INSUFFICIENT_CONTEXT",
                },
            }

        # Step 2: Generate answer
        response = self.chain.invoke({"question": query, "context": context})

        # Step 3: Validate citations
        citation_validation = self.validate_citations(answer=response, sources=sources)

        # Step 4: Verify factual support
        answer_verification = self.verify_answer(
            query=query, answer=response, context=context
        )

        # Step 5: Prepare final answer
        if (
            not citation_validation["is_valid"]
            or not citation_validation["has_citations"]
            or not answer_verification["is_supported"]
        ):
            final_answer = (
                "I could not confidently verify the generated answer "
                "against the available documents. Please try rephrasing "
                "your question or provide more relevant documents."
            )
        else:
            final_answer = response

        return {
            "answer": final_answer,
            "draft_answer": response,
            "sources": sources,
            "citation_validation": citation_validation,
            "answer_verification": answer_verification,
        }

    def rewrite_question(self, question, chat_history=None):
        """
        Convert a follow-up question into a standalone question.
        """

        # No history: use the original question
        if not chat_history:
            return question

        # Format conversation history
        history_text = ""

        for message in chat_history[-6:]:
            role = message["role"]
            content = message["content"]

            history_text += f"{role}: {content}\n"

        # Rewrite the latest question
        standalone_question = self.question_rewriter_chain.invoke(
            {"chat_history": history_text, "question": question}
        )

        return standalone_question.strip()
