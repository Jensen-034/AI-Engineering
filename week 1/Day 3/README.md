
# 📚 PDF Question Answering Chatbot – RAG Pipeline

A PDF Question Answering Chatbot built using Retrieval-Augmented Generation (RAG). The application allows users to upload PDF documents and ask questions about their content. It retrieves relevant information using semantic search and generates context-aware answers using the Groq LLM API.

## 🚀 Project Overview

This project demonstrates how to build a custom RAG pipeline by implementing each component independently, without relying on high-level RAG frameworks.

The pipeline extracts text from PDF documents, splits it into smaller chunks, converts the chunks into vector embeddings, stores them in ChromaDB, retrieves relevant content based on user queries, and generates answers using a Large Language Model.

The project provides:
- A Streamlit-based interactive PDF chatbot.
- A modular RAG pipeline with independently implemented components.
- A standalone command-line interface for asking questions.

## ✨ Features

- **PDF Ingestion:** Extract text and page numbers using PyPDF.
- **Text Chunking:** Split extracted text into manageable chunks with overlapping content.
- **Embedding Generation:** Generate semantic embeddings using Sentence Transformers.
- **Vector Storage:** Store document chunks and embeddings in persistent ChromaDB.
- **Semantic Retrieval:** Retrieve the top 3 relevant chunks using cosine similarity.
- **LLM Integration:** Generate answers using Groq's GPT-OSS-20B model.
- **Source Tracking:** Display the PDF page numbers used to generate answers.
- **Interactive Chat:** Ask questions through a Streamlit chat interface.
- **Conversation History:** Maintain chat history during the Streamlit session.

## 🏗️ RAG Architecture

```text
              PDF Document
                   |
                   v
             PDF Ingestion
                (PyPDF)
                   |
                   v
              Text Chunking
          (Chunk Size: 500)
          (Overlap: 100)
                   |
                   v
           Embedding Generation
          (all-MiniLM-L6-v2)
                   |
                   v
             Vector Storage
               (ChromaDB)
                   |
                   v
              User Query
                   |
                   v
           Query Embedding
                   |
                   v
          Semantic Retrieval
              (Top 3)
                   |
                   v
           Context Formation
                   |
                   v
             Groq LLM
           (GPT-OSS-20B)
                   |
                   v
             Final Answer
                   |
                   v
            Source Page Numbers
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive chatbot interface |
| PyPDF | PDF text extraction |
| Sentence Transformers | Embedding generation |
| all-MiniLM-L6-v2 | Pre-trained embedding model |
| NumPy | Numerical operations and embedding storage |
| ChromaDB | Persistent vector database |
| Groq API | LLM-based answer generation |
| python-dotenv | Environment variable management |
| SQLite / pysqlite3 | ChromaDB database compatibility |

## 📂 Project Structure

```text
Day 3/
│
├── app.py              # Streamlit chatbot application
├── ingestion.py        # PDF text extraction
├── chunking.py         # Text chunking logic
├── embeddings.py       # Embedding generation
├── vector_store.py     # ChromaDB storage
├── retrieval.py        # Semantic retrieval
├── llm.py              # Groq LLM integration
├── rag_pipeline.py     # Complete RAG pipeline
│
├── sample.pdf          # Sample input document
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Git ignored files
└── README.md           # Project documentation
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Jensen-034/AI-Engineering.git
```

### 2. Navigate to Day 3

```bash
cd "AI-Engineering/week 1/Day 3"
```

### 3. Create a Virtual Environment

```bash
python3 -m venv venv
```

### 4. Activate the Environment

Linux / macOS:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🔑 Environment Configuration

Create a `.env` file in the Day 3 directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

You can obtain an API key from:

https://console.groq.com/keys

## ▶️ Running the Application

### Option 1: Streamlit Application

Run:

```bash
streamlit run app.py
```

1. Open the Streamlit application in your browser.
2. Upload a PDF document.
3. Wait for the document to be processed.
4. Enter your question in the chat interface.
5. View the generated answer and source page numbers.

### Option 2: Standalone RAG Pipeline

First, process the sample PDF and generate embeddings:

```bash
python embeddings.py
```

Store the embeddings and document chunks in ChromaDB:

```bash
python vector_store.py
```

Run the command-line chatbot:

```bash
python rag_pipeline.py
```

Enter questions about the document. Type `exit` to stop the chatbot.

## 🔍 How the RAG Pipeline Works

### 1. PDF Ingestion
The PyPDF library extracts text from each PDF page while preserving page numbers as metadata.

### 2. Text Chunking
The extracted text is divided into smaller chunks of 500 characters with an overlap of 100 characters to preserve contextual continuity.

### 3. Embedding Generation
The Sentence Transformers model `all-MiniLM-L6-v2` converts each text chunk into a numerical vector representation.

Embeddings are normalized before storage.

### 4. Vector Storage
ChromaDB stores document chunks, their embeddings, and associated page metadata using cosine distance.

### 5. Semantic Retrieval
When a user asks a question, the query is converted into an embedding. ChromaDB retrieves the three most relevant document chunks.

### 6. Context Formation
The retrieved chunks are combined into a context containing their respective page numbers.

### 7. Answer Generation
The retrieved context and user question are passed to the Groq API using the `openai/gpt-oss-20b` model.

The LLM is instructed to answer using the supplied context and provide a fallback response when the information is unavailable.

### 8. Response Generation
The generated answer is displayed along with the source PDF page numbers.

## 🔮 Future Improvements

- Support multiple PDF documents simultaneously.
- Add conversation-aware retrieval.
- Implement advanced chunking strategies.
- Introduce hybrid search combining keyword and semantic retrieval.
- Add reranking for improved retrieval accuracy.
- Support additional document formats.

## 👨‍💻 Author

**Jensen Joseph**

[GitHub](https://github.com/Jensen-034)

[LinkedIn](https://linkedin.com/in/jensen-joseph-3489922a8)

---

⭐ If you find this project useful, consider giving the repository a star.
