
import os

from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
)
from llama_index.core.memory import ChatMemoryBuffer

from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


# =====================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")


# =====================================
# 2. CONFIGURE LLM
# =====================================

llm = Groq(
    model="openai/gpt-oss-20b",
    api_key=api_key,
    temperature=0.2,
)


# =====================================
# 3. CONFIGURE EMBEDDING MODEL
# =====================================

embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)


Settings.llm = llm
Settings.embed_model = embed_model


# =====================================
# 4. LOAD DOCUMENTS
# =====================================

documents = SimpleDirectoryReader(
    input_dir="documents"
).load_data()

print(f"\nTotal documents loaded: {len(documents)}")


# =====================================
# 5. CREATE VECTOR INDEX
# =====================================

index = VectorStoreIndex.from_documents(
    documents
)

print("Vector index created successfully!")


# =====================================
# 6. CREATE RETRIEVER
# =====================================

retriever = index.as_retriever(
    similarity_top_k=3
)


# =====================================
# 7. CREATE CHAT MEMORY
# =====================================

memory = ChatMemoryBuffer.from_defaults(
    token_limit=3000
)


# =====================================
# 8. CREATE CHAT ENGINE
# =====================================

chat_engine = index.as_chat_engine(
    chat_mode="context",
    memory=memory,
    llm=llm,
    similarity_top_k=3,
    verbose=True,
)


# =====================================
# 9. CHATBOT INTERFACE
# =====================================

print("\n================================")
print("   CONVERSATIONAL RAG CHATBOT")
print("================================")
print("Ask questions about your documents.")
print("Type 'exit' to stop.\n")


while True:

    query = input("You: ").strip()

    if query.lower() in ["exit", "quit"]:
        print("Chatbot: Goodbye!")
        break

    if not query:
        continue

    try:
        response = chat_engine.chat(query)

        print("\nChatbot:", response, "\n")

    except Exception as e:
        print("Error:", e)
