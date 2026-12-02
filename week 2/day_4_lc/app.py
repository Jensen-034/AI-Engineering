
# SQLite compatibility fix for ChromaDB on this system
import sys
import pysqlite3

sys.modules["sqlite3"] = pysqlite3

import os
import io
import json
import csv
import requests
import streamlit as st
import pandas as pd

from dotenv import load_dotenv
from pptx import Presentation

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    BSHTMLLoader,
)

from chromadb import PersistentClient


# ---------------- CONFIGURATION ----------------

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "enterprise_documents"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

st.set_page_config(
    page_title="Enterprise RAG Chatbot",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Enterprise RAG Chatbot")
st.caption("Ask questions across your uploaded documents using LangChain.")

if not GROQ_API_KEY or not JINA_API_KEY:
    st.error("Add GROQ_API_KEY and JINA_API_KEY to your .env file.")
    st.stop()


# ---------------- JINA EMBEDDINGS ----------------

class JinaEmbeddings(Embeddings):
    """Generate document and query embeddings through Jina's API."""

    def __init__(self, api_key):
        self.api_key = api_key
        self.url = "https://api.jina.ai/v1/embeddings"
        self.model = "jina-embeddings-v2-base-en"

    def _embed(self, texts):
        results = []

        # Process texts in batches
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]

            response = requests.post(
                self.url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "input": batch,
                    "embedding_type": "float",
                    "normalized": True,
                },
                timeout=60,
            )

            response.raise_for_status()
            items = response.json()["data"]
            items.sort(key=lambda item: item["index"])

            results.extend(item["embedding"] for item in items)

        return results

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


embeddings = JinaEmbeddings(JINA_API_KEY)


# ---------------- DOCUMENT LOADING ----------------

SUPPORTED_TYPES = [
    "pdf", "docx", "txt", "md",
    "csv", "html", "htm", "json",
    "xlsx", "pptx",
]


def load_uploaded_file(uploaded_file):
    """Load a supported file and return LangChain Documents."""

    filename = uploaded_file.name
    extension = filename.rsplit(".", 1)[-1].lower()

    raw_bytes = uploaded_file.getvalue()
    documents = []

    # Save temporarily so LangChain file loaders can read the file
    temp_path = os.path.join(DATA_DIR, filename)

    with open(temp_path, "wb") as file:
        file.write(raw_bytes)

    try:
        if extension == "pdf":
            documents = PyPDFLoader(temp_path).load()

        elif extension == "docx":
            documents = Docx2txtLoader(temp_path).load()

        elif extension in ("txt", "md"):
            documents = TextLoader(
                temp_path,
                encoding="utf-8",
                autodetect_encoding=True,
            ).load()

        elif extension == "csv":
            documents = CSVLoader(temp_path, encoding="utf-8").load()

        elif extension in ("html", "htm"):
            documents = BSHTMLLoader(temp_path).load()

        elif extension == "json":
            parsed = json.loads(raw_bytes.decode("utf-8"))
            documents = [
                Document(
                    page_content=json.dumps(
                        parsed, ensure_ascii=False, indent=2
                    ),
                    metadata={"source": filename},
                )
            ]

        elif extension == "xlsx":
            workbook = pd.ExcelFile(io.BytesIO(raw_bytes))

            for sheet_name in workbook.sheet_names:
                dataframe = pd.read_excel(
                    workbook, sheet_name=sheet_name
                ).fillna("")

                documents.append(
                    Document(
                        page_content=(
                            f"Sheet: {sheet_name}\n"
                            + dataframe.to_csv(index=False)
                        ),
                        metadata={
                            "source": filename,
                            "sheet": sheet_name,
                        },
                    )
                )

        elif extension == "pptx":
            presentation = Presentation(io.BytesIO(raw_bytes))

            for slide_number, slide in enumerate(
                presentation.slides, start=1
            ):
                parts = []

                for shape in slide.shapes:
                    if getattr(shape, "has_text_frame", False):
                        if shape.text.strip():
                            parts.append(shape.text.strip())

                    if getattr(shape, "has_table", False):
                        for row in shape.table.rows:
                            parts.append(
                                " | ".join(cell.text for cell in row.cells)
                            )

                if parts:
                    documents.append(
                        Document(
                            page_content="\n".join(parts),
                            metadata={
                                "source": filename,
                                "slide": slide_number,
                            },
                        )
                    )

        else:
            raise ValueError(f"Unsupported file type: {extension}")

        # Preserve the original uploaded filename in metadata
        for document in documents:
            document.metadata["source"] = filename

        return documents

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ---------------- TEXT SPLITTING ----------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)


# ---------------- VECTOR DATABASE ----------------

def get_chroma_client():
    return PersistentClient(path=CHROMA_DIR)


def open_existing_vectorstore():
    client = get_chroma_client()

    try:
        collection = client.get_collection(COLLECTION_NAME)

        if collection.count() == 0:
            return None

        return Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )

    except Exception:
        return None


def create_vectorstore(documents):
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text was extracted from the uploaded files.")

    client = get_chroma_client()

    # Replace the previous indexed document collection
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=client,
        collection_name=COLLECTION_NAME,
    )

    return vectorstore, len(chunks)


# ---------------- LANGCHAIN RAG CHAIN ----------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=GROQ_API_KEY,
)

prompt = ChatPromptTemplate.from_template(
    """
You are an enterprise document assistant.

Answer the question using only the supplied document context.
If the answer is not available in the context, say:
"I couldn't find that information in the uploaded documents."

Do not invent facts. Keep the answer clear and useful.

Document context:
{context}

Question:
{question}

Answer:
"""
)

rag_chain = prompt | llm | StrOutputParser()


def answer_question(question, vectorstore):
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return (
            "I couldn't find relevant information in the uploaded documents.",
            [],
        )

    context_parts = []
    sources = []

    for document in retrieved_docs:
        metadata = document.metadata
        source = metadata.get("source", "Unknown file")

        location = ""
        if "page" in metadata:
            location = f", page {metadata['page'] + 1}"
        elif "slide" in metadata:
            location = f", slide {metadata['slide']}"
        elif "sheet" in metadata:
            location = f", sheet {metadata['sheet']}"

        context_parts.append(
            f"Source: {source}{location}\n"
            f"{document.page_content}"
        )

        citation = f"{source}{location}"
        if citation not in sources:
            sources.append(citation)

    answer = rag_chain.invoke(
        {
            "context": "\n\n".join(context_parts),
            "question": question,
        }
    )

    return answer, sources


# ---------------- STREAMLIT INTERFACE ----------------

with st.sidebar:
    st.header("📂 Upload documents")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
    )

    st.caption(
        "Supported: PDF, DOCX, TXT, MD, CSV, HTML, JSON, XLSX and PPTX."
    )

    if st.button(
        "Process documents",
        type="primary",
        disabled=not uploaded_files,
    ):
        all_documents = []

        try:
            with st.spinner("Loading and indexing documents..."):
                for uploaded_file in uploaded_files:
                    all_documents.extend(
                        load_uploaded_file(uploaded_file)
                    )

                if not all_documents:
                    st.error("No readable text was found.")
                else:
                    vectorstore, chunk_count = create_vectorstore(
                        all_documents
                    )

                    st.session_state["indexed"] = True
                    st.session_state["chunk_count"] = chunk_count
                    st.session_state["file_names"] = [
                        f.name for f in uploaded_files
                    ]
                    st.session_state["messages"] = []

                    st.success(
                        f"Indexed {len(all_documents)} document sections "
                        f"into {chunk_count} chunks."
                    )

        except Exception as error:
            st.error(f"Processing failed: {error}")

    st.divider()

    if st.session_state.get("indexed"):
        st.success("Documents indexed")
        st.write(
            f"**Files:** {len(st.session_state.get('file_names', []))}"
        )
        st.write(
            f"**Chunks:** {st.session_state.get('chunk_count', 0)}"
        )


if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "indexed" not in st.session_state:
    st.session_state["indexed"] = False

# Reopen the persisted index after a Streamlit rerun or restart
vectorstore = open_existing_vectorstore()

if vectorstore is not None:
    st.session_state["indexed"] = True

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.write(f"- {source}")

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=vectorstore is None,
)

if question:
    st.session_state["messages"].append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating answer..."):
                answer, sources = answer_question(
                    question, vectorstore
                )

            st.markdown(answer)

            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.write(f"- {source}")

            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )

        except Exception as error:
            st.error(f"Could not generate an answer: {error}")
