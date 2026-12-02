import os
from dotenv import load_dotenv
from llama_index.llms.groq import Groq

load_dotenv()

llm = Groq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY")
)

import sys
import pysqlite3

sys.modules["sqlite3"] = pysqlite3

import chromadb

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.retrievers.bm25 import BM25Retriever

# 1. Load documents
documents = SimpleDirectoryReader(
    input_dir="./documents"
).load_data()

# 2. Add metadata
metadata_mapping = {
    "ai.txt": {"category": "AI", "department": "Research", "year": 2026},
    "python.txt": {"category": "Programming", "department": "Engineering", "year": 2026},
    "rag.txt": {"category": "RAG", "department": "Research", "year": 2026},
    "llamaindex.txt": {"category": "LlamaIndex", "department": "Engineering", "year": 2026}
}

for document in documents:
    file_name = document.metadata.get("file_name")
    document.metadata.update(metadata_mapping.get(file_name, {}))

# 3. Create nodes for BM25
splitter = SentenceSplitter(
    chunk_size=256,
    chunk_overlap=40
)
nodes = splitter.get_nodes_from_documents(documents)

# 4. Load existing ChromaDB
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

client = chromadb.PersistentClient(path="./storage/chroma")
collection = client.get_collection(name="advanced_retrieval")

vector_store = ChromaVectorStore(
    chroma_collection=collection
)

index = VectorStoreIndex.from_vector_store(
    vector_store,
    embed_model=embed_model
)

# 5. Create vector retriever
vector_retriever = index.as_retriever(
    similarity_top_k=3
)

# 6. Create BM25 retriever
bm25_retriever = BM25Retriever.from_defaults(
    nodes=nodes,
    similarity_top_k=3
)

hybrid_retriever = QueryFusionRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    similarity_top_k=3,
    num_queries=1,
    mode="reciprocal_rerank",
    use_async=False,
    llm=llm
)

# 8. Execute hybrid search
query = "How does LlamaIndex support advanced RAG retrieval?"

results = hybrid_retriever.retrieve(query)

# 9. Display results
for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Score:", result.score)
    print("Text:", result.node.text)
    print("Metadata:", result.node.metadata)
