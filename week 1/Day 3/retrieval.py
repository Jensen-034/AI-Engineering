
import sys
import pysqlite3

# Use compatible SQLite before importing ChromaDB
sys.modules["sqlite3"] = pysqlite3

import chromadb
from sentence_transformers import SentenceTransformer

# Step 1: Load the embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Connect to the existing database
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="pdf_knowledge"
)

# Step 3: Define the search function
def search_pdf(question, top_k=3):
    # Convert the question into a vector
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Retrieve the most relevant chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    return results


# Step 4: Test with a question
if __name__ == "__main__":
    question = input("Ask a question about your PDF: ").strip()

    if not question:
        print("Please enter a question.")
    elif collection.count() == 0:
        print("The ChromaDB collection is empty.")
    else:
        results = search_pdf(question)

        print("\nRelevant passages:")

        for i, document in enumerate(
            results["documents"][0], start=1
        ):
            metadata = results["metadatas"][0][i - 1]
            distance = results["distances"][0][i - 1]

            print(f"\n--- Result {i} ---")
            print("PDF page:", metadata["page"])
            print("Distance:", round(distance, 4))
            print("Text:", document)
