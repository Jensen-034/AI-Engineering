import os
import sys
import pysqlite3

# SQLite compatibility for ChromaDB
sys.modules["sqlite3"] = pysqlite3

import chromadb

from dotenv import load_dotenv

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext
)

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SentenceTransformerRerank

from llama_index.core.vector_stores import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator
)

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.llms.groq import Groq

load_dotenv()

# Initialize embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Initialize Groq LLM
llm = Groq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY")
)

print("Models initialized successfully!")

# 1. Load documents
documents = SimpleDirectoryReader(
    input_dir="./documents"
).load_data()

# 2. Add custom metadata
metadata_map = {
    "ai.txt": {
        "category": "AI",
        "department": "Research",
        "year": 2026
    },
    "python.txt": {
        "category": "Programming",
        "department": "Engineering",
        "year": 2026
    },
    "rag.txt": {
        "category": "RAG",
        "department": "Research",
        "year": 2026
    },
    "llamaindex.txt": {
        "category": "LlamaIndex",
        "department": "Engineering",
        "year": 2026
    }
}

for doc in documents:
    filename = os.path.basename(doc.metadata["file_path"])
    doc.metadata.update(metadata_map.get(filename, {}))

# 3. Convert documents into nodes
splitter = SentenceSplitter(
    chunk_size=256,
    chunk_overlap=40
)

nodes = splitter.get_nodes_from_documents(documents)

# Apply metadata filtering to BM25 candidates
research_nodes = [
    node for node in nodes
    if node.metadata.get("department") == "Research"
]

bm25_retriever = BM25Retriever.from_defaults(
    nodes=research_nodes,
    similarity_top_k=4
)

# 5. Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path="./storage/chroma"
)

collection = client.get_collection(
    name="advanced_retrieval"
)

vector_store = ChromaVectorStore(
    chroma_collection=collection
)

index = VectorStoreIndex.from_vector_store(
    vector_store,
    embed_model=embed_model
)

# 6. Initialize dense retriever
vector_retriever = index.as_retriever(
    similarity_top_k=4
)

print("Documents loaded:", len(documents))
print("Nodes created:", len(nodes))
print("Dense and BM25 retrievers initialized!")

# 7. Metadata filtering
filters = MetadataFilters(
    filters=[
        MetadataFilter(
            key="department",
            value="Research",
            operator=FilterOperator.EQ
        )
    ]
)

# 8. Apply metadata filter to dense retriever
vector_retriever = index.as_retriever(
    similarity_top_k=4,
    filters=filters
)

# 9. Initialize hybrid retriever
hybrid_retriever = QueryFusionRetriever(
    retrievers=[
        vector_retriever,
        bm25_retriever
    ],
    similarity_top_k=4,
    num_queries=1,
    mode="reciprocal_rerank",
    use_async=False,
    llm=llm
)

print("Hybrid retriever initialized successfully!")

# 10. Query transformation
def transform_query(user_query):

    prompt = f"""
    Rewrite the following question into a concise,
    search-optimized query.

    Preserve the original intent.
    Include important technical keywords.
    Return only the rewritten query.

    Question: {user_query}
    """

    response = llm.complete(prompt)

    return response.text.strip()


# 11. Initialize Cross-Encoder reranker
reranker = SentenceTransformerRerank(
    model="BAAI/bge-reranker-base",
    top_n=3
)

print("Query transformation and reranker initialized!")

# 12. Complete retrieval pipeline
def retrieve_documents(user_query):

    print("\nOriginal Query:", user_query)

    # Step 1: Transform query
    transformed_query = transform_query(user_query)

    print("Transformed Query:", transformed_query)

    # Step 2: Hybrid retrieval
    retrieved_nodes = hybrid_retriever.retrieve(
        transformed_query
    )

    print("\nDocuments retrieved:", len(retrieved_nodes))

    # Step 3: Cross-Encoder reranking
    reranked_nodes = reranker.postprocess_nodes(
        retrieved_nodes,
        query_str=transformed_query
    )

    print("\nDocuments after reranking:", len(reranked_nodes))

    return reranked_nodes

def generate_answer(user_query, retrieved_nodes):

    context = "\n\n".join(
        [
            node.node.text
            for node in retrieved_nodes
        ]
    )

    prompt = f"""
    You are a technical AI assistant.

    Answer the user's question using only the
    information provided in the context.

    If the answer is not available in the context,
    say that you don't have enough information.

    Context:
    {context}

    Question:
    {user_query}

    Answer:
    """

    response = llm.complete(prompt)

    return response.text.strip()




if __name__ == "__main__":

    query = "How does RAG help LLMs answer questions using external knowledge?"

    # Step 1: Retrieve relevant documents
    results = retrieve_documents(query)

    # Step 2: Generate final answer
    answer = generate_answer(query, results)

    print("\n" + "=" * 50)
    print("FINAL GENERATED ANSWER")
    print("=" * 50)

    print(answer)

    # Step 3: Display source documents
    print("\nSOURCES")

    for result in results:
        print(
            result.node.metadata.get("file_name"),
            "|",
            result.node.metadata.get("category")
        )