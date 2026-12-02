import sys
import pysqlite3

# Fix SQLite compatibility BEFORE importing ChromaDB
sys.modules["sqlite3"] = pysqlite3
import streamlit as st
import os
import tempfile

from ingestion import extract_text
from chunking import create_chunks
from sentence_transformers import SentenceTransformer
import numpy as np
import chromadb


# Fix SQLite compatibility for ChromaDB on this setup
sys.modules["sqlite3"] = pysqlite3

st.set_page_config(
    page_title="PDF Q&A Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF Q&A Chatbot")
st.write("Upload a PDF and ask questions about its contents.")

# Load embedding model once and reuse it
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_embedding_model()

# Persistent ChromaDB connection
@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection(
        name="pdf_knowledge",
        metadata={"hnsw:space": "cosine"}
    )


collection = get_chroma_collection()

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)

# Process uploaded PDF
if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()

    # Only process a different upload once per session
    import hashlib
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if st.session_state.get("file_hash") != file_hash:
        with tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False
        ) as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        try:
            with st.spinner("Processing PDF..."):
                pages = extract_text(temp_path)
                chunks = create_chunks(pages)

                if not chunks:
                    st.error(
                        "No text could be extracted from this PDF."
                    )
                    st.stop()

                texts = [chunk["text"] for chunk in chunks]

                vectors = model.encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )

                # Replace the old document in this collection
                old_ids = collection.get()["ids"]
                if old_ids:
                    collection.delete(ids=old_ids)

                ids = [
                    "{}_chunk_{}".format(file_hash[:12], i)
                    for i in range(len(chunks))
                ]

                collection.upsert(
                    ids=ids,
                    documents=texts,
                    embeddings=vectors.tolist(),
                    metadatas=[
                        {"page": int(chunk["page"])}
                        for chunk in chunks
                    ]
                )

                st.session_state["file_hash"] = file_hash
                st.session_state["chat_history"] = []

                st.success(
                    "PDF processed! {} pages and {} chunks.".format(
                        len(pages), len(chunks)
                    )
                )

        except Exception as error:
            st.error("Could not process PDF: {}".format(error))

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

# Chat section
if collection.count() > 0:
    st.subheader("Ask questions about your PDF")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your document...")

    if question:
        st.session_state["chat_history"].append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your PDF..."):
                query_vector = model.encode(
                    question,
                    normalize_embeddings=True
                ).tolist()

                results = collection.query(
                    query_embeddings=[query_vector],
                    n_results=min(3, collection.count()),
                    include=["documents", "metadatas"]
                )

                documents = results["documents"][0]
                metadatas = results["metadatas"][0]

                context = "\n\n".join(
                    "Page {}:\n{}".format(
                        metadata["page"], document
                    )
                    for document, metadata in zip(
                        documents, metadatas
                    )
                )

                try:
                    from llm import generate_answer

                    answer = generate_answer(question, context)

                    pages_used = sorted(set(
                        metadata["page"]
                        for metadata in metadatas
                    ))

                    answer += "\n\n**Source pages:** {}".format(
                        ", ".join(map(str, pages_used))
                    )

                except Exception as error:
                    answer = "Could not generate an answer: {}".format(
                        error
                    )

                st.markdown(answer)

        st.session_state["chat_history"].append({
            "role": "assistant",
            "content": answer
        })

else:
    st.info("Upload a PDF to start chatting.")
