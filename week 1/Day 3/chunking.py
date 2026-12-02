
from ingestion import extract_text

PDF_PATH = "sample.pdf"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def create_chunks(pages):
    chunks = []

    for page in pages:
        text = page["text"].strip()

        if not text:
            continue

        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


if __name__ == "__main__":
    pages = extract_text(PDF_PATH)
    chunks = create_chunks(pages)

    print("Total pages:", len(pages))
    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:5], start=1):
        print(f"\n--- Chunk {i} ---")
        print("Source page:", chunk["page"])
        print(chunk["text"])

    print("\nText chunking completed!")
