# Week 2 - Day 4: Enterprise RAG Chatbot

## Overview
An Enterprise RAG (Retrieval-Augmented Generation) chatbot built with LangChain, Groq, Jina embeddings, and ChromaDB.

Users can upload documents and ask questions about their content. The application retrieves relevant document chunks and provides context-based answers with source references.

## Features
- Upload PDF, DOCX, TXT, MD, CSV, HTML, JSON, XLSX, and PPTX files.
- Load documents using LangChain document loaders.
- Split documents into manageable chunks.
- Generate embeddings using the Jina Embeddings API.
- Store and persist document embeddings in ChromaDB.
- Retrieve the top 4 relevant chunks using similarity search.
- Generate answers using the Groq LLM.
- Display source references with answers.
- Maintain chat history using Streamlit session state.

## Concepts Covered
- **Document Loaders:** Extract content from different file formats.
- **Text Splitting:** Split documents into chunks of 1,000 characters with 150 characters of overlap.
- **Embeddings:** Convert text into numerical vector representations using Jina.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Similarity Search:** Retrieve the 4 most relevant document chunks.
- **RAG Pipeline:** Combine retrieved context with the user's question to generate grounded answers.
- **Source Attribution:** Identify the documents used to generate an answer.
- **Persistent Storage:** Retain document embeddings in the ChromaDB database.

## Technologies
- Python
- Streamlit
- LangChain
- Groq
- Jina Embeddings
- ChromaDB
- SQLite
- Requests

## Project Structure
```text
day_4_lc/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── .env
├── data/
├── chroma_db/
└── venv/
