
import sys
import pysqlite3

sys.modules["sqlite3"] = pysqlite3

import chromadb

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# 1. Load embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# 2. Connect to ChromaDB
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

# 3. Retrieve initial candidates
retriever = index.as_retriever(
    similarity_top_k=4
)

query = "Explain how RAG retrieves information for LLMs"

nodes = retriever.retrieve(query)

print("\nBEFORE RERANKING")

for i, node in enumerate(nodes, start=1):
    print(f"\nRank {i}")
    print("Score:", node.score)
    print("Text:", node.node.text[:200])

# 4. Initialize Cross-Encoder reranker
reranker = SentenceTransformerRerank(
    model="BAAI/bge-reranker-base",
    top_n=3
)

# 5. Rerank retrieved candidates
reranked_nodes = reranker.postprocess_nodes(
    nodes,
    query_str=query
)

print("\nAFTER RERANKING")

for i, node in enumerate(reranked_nodes, start=1):
    print(f"\nRank {i}")
    print("Score:", node.score)
    print("Text:", node.node.text[:200])
