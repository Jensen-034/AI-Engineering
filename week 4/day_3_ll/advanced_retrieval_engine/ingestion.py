
import sys
import pysqlite3

sys.modules["sqlite3"] = pysqlite3

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

# 1. Load documents
documents = SimpleDirectoryReader(
    input_dir="./documents"
).load_data()

print(f"Total documents loaded: {len(documents)}")

# 2. Add custom metadata
metadata_mapping = {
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

for document in documents:
    file_name = document.metadata.get("file_name")

    document.metadata.update(
        metadata_mapping.get(file_name, {})
    )

# 3. Split documents into nodes
splitter = SentenceSplitter(
    chunk_size=256,
    chunk_overlap=40
)

nodes = splitter.get_nodes_from_documents(documents)

print(f"Total nodes created: {len(nodes)}")

# 4. Inspect nodes and metadata
for i, node in enumerate(nodes, start=1):
    print(f"\nNode {i}")
    print("Text:", node.text[:150])
    print("Metadata:", node.metadata)

# 5. Initialize embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# 6. Create persistent ChromaDB client
chroma_client = chromadb.PersistentClient(
    path="./storage/chroma"
)

# 7. Create or access collection
collection = chroma_client.get_or_create_collection(
    name="advanced_retrieval"
)

# 8. Connect ChromaDB with LlamaIndex
vector_store = ChromaVectorStore(
    chroma_collection=collection
)

storage_context = StorageContext.from_defaults(
    vector_store=vector_store
)

# 9. Create vector index
index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    embed_model=embed_model
)

print("\nEmbeddings generated and stored successfully!")
print("Total vectors:", collection.count())

