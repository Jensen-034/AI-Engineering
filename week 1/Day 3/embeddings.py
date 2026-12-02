
from ingestion import extract_text
from chunking import create_chunks
from sentence_transformers import SentenceTransformer
import numpy as np
import json

PDF_PATH = "sample.pdf"

# Step 1: Extract text from the PDF
print("Extracting PDF text...")
pages = extract_text(PDF_PATH)

# Step 2: Split the text into chunks
print("Creating text chunks...")
chunks = create_chunks(pages)

if not chunks:
    raise ValueError("No text chunks found in the PDF.")

# Step 3: Load the embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 4: Generate embeddings for each chunk
print("Generating embeddings...")
texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Step 5: Display the results
print("\nTotal pages:", len(pages))
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nFirst chunk:")
print(chunks[0]["text"])

print("\nFirst 10 embedding values:")
print(embeddings[0][:10])

# Step 6: Save embeddings
np.save("embeddings.npy", embeddings)

# Save chunks and page numbers
with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)

print("\nSaved embeddings.npy")
print("Saved chunks.json")
print("Embedding generation completed!")
