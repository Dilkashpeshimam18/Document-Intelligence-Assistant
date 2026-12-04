from evaluation.dataset import EvaluationDataset
from embedding.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore
from retrieval.retriever import DocumentRetriever

# Load evaluation questions
dataset = EvaluationDataset().load_dataset()

# Initialize embedding model and vector store
embedding = EmbeddingModel()

db = ChromaVectorStore(
    embedding_model=embedding.model,
    persist_directory="./data/chroma_db",
    collection_name="document_intelligence_v2"
)

retriever = DocumentRetriever(db)

print("\nRETRIEVAL COVERAGE TEST")
print("=" * 70)

for index, item in enumerate(dataset, start=1):
    question = item["question"]

    documents = retriever.similarity_search(
        query=question,
        k=3
    )

    print(f"\n{index}. {question}")
    print(f"Retrieved documents: {len(documents)}")

    for doc in documents:
        print(
            "  -",
            doc.metadata.get("file_name", "Unknown"),
            "|",
            doc.page_content[:180].replace("\n", " ")
        )