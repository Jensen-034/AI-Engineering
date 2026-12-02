
import sys
import pysqlite3

sys.modules["sqlite3"] = pysqlite3

import chromadb
from llama_index.core.vector_stores import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator
)
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# 1. Load embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# 2. Connect to existing ChromaDB
chroma_client = chromadb.PersistentClient(
    path="./storage/chroma"
)

collection = chroma_client.get_collection(
    name="advanced_retrieval"
)

vector_store = ChromaVectorStore(
    chroma_collection=collection
)

# 3. Reconstruct index from existing vector store
index = VectorStoreIndex.from_vector_store(
    vector_store,
    embed_model=embed_model
)

filters = MetadataFilters(
    filters=[
        MetadataFilter(
            key="department",
            value="Research",
            operator=FilterOperator.EQ
        )
    ]
)

retriever = index.as_retriever(
    similarity_top_k=3,
    filters=filters
)
# 5. Search
query = "Artificial Intelligence applications"

results = retriever.retrieve(query)

# 6. Display results
for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Score:", result.score)
    print("Text:", result.node.text)
    print("Metadata:", result.node.metadata)
