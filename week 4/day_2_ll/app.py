import os
from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage
)

from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq


# Load environment variables
load_dotenv()

# Configure embedding model
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Configure Groq LLM
Settings.llm = Groq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY")
)

# Project configuration
DOCUMENT_PATH = "/home/bandaru/jensen/week 4/day_1_ll/documents"
STORAGE_PATH = "./storage"


# Create or load index
if os.path.exists(STORAGE_PATH):

    print("Loading existing index...")

    storage_context = StorageContext.from_defaults(
        persist_dir=STORAGE_PATH
    )

    index = load_index_from_storage(storage_context)

    print("Index loaded successfully!")

else:

    print("Creating new index...")

    documents = SimpleDirectoryReader(
        DOCUMENT_PATH
    ).load_data()

    splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=50
    )

    nodes = splitter.get_nodes_from_documents(documents)

    index = VectorStoreIndex(nodes)

    index.storage_context.persist(
        persist_dir=STORAGE_PATH
    )

    print("Index created and persisted successfully!")


# Create query engine
query_engine = index.as_query_engine(
    similarity_top_k=3
)


# Interactive question-answering loop
print("\n===== Persistent RAG System =====")
print("Ask questions about your documents.")
print("Type 'exit' to quit.\n")

while True:

    question = input("Ask your question: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    response = query_engine.query(question)

    print("\nAnswer:")
    print(response)

    print("\nSources:")

    for source in response.source_nodes:
        print("-", source.metadata.get("file_name"))

    print("\n" + "-" * 50)