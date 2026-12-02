import sys
import pysqlite3

sys.modules["sqlite3"] = pysqlite3

import chromadb
import numpy as np
import json
# Step 1: Load text chunks
with open("chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Step 2: Load embedding vectors
embeddings = np.load("embeddings.npy")

# Step 3: Validate the data
if len(chunks) != len(embeddings):
    raise ValueError(
        "Number of chunks does not match number of embeddings."
    )

# Step 4: Create a persistent ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# Step 5: Create or access a collection
collection = client.get_or_create_collection(
    name="pdf_knowledge",
    metadata={"hnsw:space": "cosine"}
)

# Step 6: Prepare unique IDs
ids = [f"chunk_{i}" for i in range(len(chunks))]

# Step 7: Store chunks, embeddings, and page numbers
collection.upsert(
    ids=ids,
    documents=[chunk["text"] for chunk in chunks],
    embeddings=embeddings.tolist(),
    metadatas=[
        {"page": int(chunk["page"])}
        for chunk in chunks
    ]
)

# Step 8: Display storage information
print("ChromaDB storage completed!")
print("Total chunks stored:", collection.count())
print("Collection name: pdf_knowledge")
print("Database location: ./chroma_db")

# Step 9: Test retrieval with a sample query
results = collection.query(
    query_embeddings=[embeddings[0].tolist()],
    n_results=min(3, len(chunks))
)

print("\nSample retrieval results:")

for i, document in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][i]

    print(f"\nResult {i + 1}")
    print("Page:", metadata["page"])
    print("Text:", document[:300])
