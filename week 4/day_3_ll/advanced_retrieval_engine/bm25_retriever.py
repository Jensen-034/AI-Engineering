
import sys
import pysqlite3

sys.modules["sqlite3"] = pysqlite3

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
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

# 3. Create nodes
splitter = SentenceSplitter(
    chunk_size=256,
    chunk_overlap=40
)

nodes = splitter.get_nodes_from_documents(documents)

# 4. Create BM25 retriever
bm25_retriever = BM25Retriever.from_defaults(
    nodes=nodes,
    similarity_top_k=3
)

# 5. Search
query = "LlamaIndex document loaders and retrievers"

results = bm25_retriever.retrieve(query)

# 6. Display results
for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Score:", result.score)
    print("Text:", result.node.text)
    print("Metadata:", result.node.metadata)
