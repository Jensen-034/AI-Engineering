# Day 1 - LangChain + Groq Chatbot

## Overview
A command-line AI chatbot built using LangChain and Groq.
It accepts user questions, sends them to an LLM, and displays
the generated responses.

## Technologies Used
- Python
- LangChain
- LangChain Core
- LangChain Groq
- Groq API
- python-dotenv

## Concepts Covered

1. ChatGroq - Connecting LangChain to Groq LLMs.
2. ChatPromptTemplate - Creating reusable prompt templates.
3. StrOutputParser - Converting model responses into strings.
4. LCEL (LangChain Expression Language) - Connecting components
   using the pipe operator.
5. Environment Variables - Securing API credentials.

## Architecture

User Input
    |
ChatPromptTemplate
    |
ChatGroq (openai/gpt-oss-20b)
    |
StrOutputParser
    |
AI Response

## Project Structure

day_1_lc/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
└── .env

## Setup Instructions

### 1. Clone the repository
Clone the AI-Engineering repository and navigate to this directory.

### 2. Create a virtual environment

python -m venv venv

### 3. Activate the environment

Linux/macOS:
source venv/bin/activate

Windows:
venv\Scripts\activate

### 4. Install dependencies

pip install -r requirements.txt

### 5. Configure API Key

Create a .env file in the project directory:

GROQ_API_KEY=your_groq_api_key

Get your API key from:
https://console.groq.com/keys

### 6. Run the application

python app.py

## Usage

- Enter a question in the terminal.
- The chatbot generates an AI response.
- Type 'exit' to terminate the application.

## Learning Outcome

Built a basic LLM chatbot using LangChain and understood
how prompts, language models, output parsers, and LCEL
work together in an application.

## Future Improvements

- Add conversation memory.
- Add a Streamlit interface.
- Implement chat history.
