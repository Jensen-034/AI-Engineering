
import os
import logging
import streamlit as st

from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    StorageContext,
    load_index_from_storage
)

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq


# ==========================================
# 1. STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Persistent RAG Assistant",
    page_icon="🤖",
    layout="centered"
)


# ==========================================
# 2. LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    filename="rag_app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True
)

logger = logging.getLogger(__name__)


# ==========================================
# 3. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

STORAGE_PATH = "./storage"


# ==========================================
# 4. INITIALIZE RAG SYSTEM
# ==========================================

@st.cache_resource
def initialize_rag():

    logger.info("Initializing RAG system")

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    # Configure embedding model
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

    # Configure Groq LLM
    Settings.llm = Groq(
        model="openai/gpt-oss-20b",
        api_key=GROQ_API_KEY
    )

    logger.info("Embedding model configured")
    logger.info("Groq LLM configured")

    # Load persisted index
    if not os.path.exists(STORAGE_PATH):
        raise FileNotFoundError(
            "Storage directory not found. Create the index first."
        )

    storage_context = StorageContext.from_defaults(
        persist_dir=STORAGE_PATH
    )

    index = load_index_from_storage(storage_context)

    logger.info("Vector index loaded successfully")

    # Create query engine
    query_engine = index.as_query_engine(
        similarity_top_k=3
    )

    logger.info("Query engine initialized")

    return query_engine


# ==========================================
# 5. LOAD RAG SYSTEM
# ==========================================

try:

    query_engine = initialize_rag()

    st.success("RAG system connected successfully!")

except Exception:

    logger.exception("Failed to initialize RAG system")

    st.error("Unable to initialize the RAG system. Check rag_app.log.")
    st.stop()


# ==========================================
# 6. APPLICATION HEADER
# ==========================================

st.title("🤖 AI Document Assistant")

st.caption(
    "Ask questions about your documents using "
    "LlamaIndex, HuggingFace and Groq."
)


# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.subheader("Knowledge Base")

    st.success("Vector index loaded")

    st.write("📄 ai.txt")
    st.write("📄 python.txt")
    st.write("📄 rag.txt")

    st.divider()

    st.subheader("Model Information")

    st.write("**LLM:** Groq")
    st.write("**Embedding:** BGE Small")
    st.write("**Framework:** LlamaIndex")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()


# ==========================================
# 8. CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display sources for assistant messages
        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("View retrieved sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"**File:** {source['file']}"
                    )

                    st.write(
                        f"Similarity Score: {source['score']}"
                    )

                    st.write(source["content"])

                    st.divider()


# ==========================================
# 9. USER QUESTION
# ==========================================

if prompt := st.chat_input(
    "Ask something about your documents..."
):

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):

        st.markdown(prompt)

    logger.info(
        "User submitted a question (%d characters)",
        len(prompt)
    )

    # ======================================
    # 10. GENERATE RESPONSE
    # ======================================

    answer = ""
    retrieved_sources = []

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching your documents..."):

                response = query_engine.query(prompt)

                answer = str(response)

                logger.info("Response generated successfully")

                logger.info(
                    "Number of retrieved sources: %d",
                    len(response.source_nodes)
                )

                # Collect retrieved sources
                for source in response.source_nodes:

                    file_name = source.metadata.get(
                        "file_name",
                        "Unknown"
                    )

                    score = source.score

                    retrieved_sources.append({
                        "file": file_name,
                        "score": score,
                        "content": source.text[:500]
                    })

                    logger.info(
                        "Retrieved source: %s | Score: %s",
                        file_name,
                        score
                    )

            # Display answer
            st.markdown(answer)

            # Display sources
            with st.expander("📚 View retrieved sources"):

                for source in retrieved_sources:

                    st.markdown(
                        f"**File:** {source['file']}"
                    )

                    st.write(
                        f"Similarity Score: {source['score']}"
                    )

                    st.write(source["content"])

                    st.divider()

        except Exception:

            logger.exception("Error during RAG query")

            answer = "Sorry, something went wrong while generating your answer."

            st.error(answer)

    # ======================================
    # 11. SAVE ASSISTANT RESPONSE
    # ======================================

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": retrieved_sources
    })
