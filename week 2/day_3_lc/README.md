# Day 3 - AI Memory Chatbot

## Overview

A conversational AI chatbot built using Streamlit and the Groq API. It maintains conversation history so the AI can remember previous messages and provide context-aware responses.

## Concepts Covered

- **Streamlit Chat UI:** Build an interactive chatbot interface.
- **Session State:** Maintain data across Streamlit reruns using `st.session_state`.
- **Conversation Buffer Memory:** Store user and assistant messages in a list.
- **Context Retention:** Send conversation history with each API request.
- **Groq REST API:** Generate responses using Groq's chat completions endpoint.
- **Error Handling:** Handle API errors and network exceptions.
- **Clear Conversation:** Reset conversation history while retaining the system prompt.

## Project Structure

    day_3_lc/
    ├── app.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    └── .env.example

## Technologies Used

- Python
- Streamlit
- Groq API
- Requests
- Python Dotenv

## Setup

### 1. Navigate to the project

    cd "week 2/day_3_lc"

### 2. Create and activate a virtual environment

    python3 -m venv venv
    source venv/bin/activate

### 3. Install dependencies

    pip install -r requirements.txt

### 4. Configure environment variables

Create a `.env` file containing:

    GROQ_API_KEY=your_groq_api_key

Do not commit your actual API key.

### 5. Run the application

    streamlit run app.py

## How It Works

1. Streamlit initializes the chatbot interface.
2. Conversation history is stored in `st.session_state.messages`.
3. When the user submits a message, it is added to the message history.
4. The complete message history is sent to the Groq API.
5. Groq generates a response using the conversation context.
6. The assistant response is added to the history and displayed.
7. The Clear Conversation button resets the conversation.

## Important Note

This project implements conversation buffer memory manually using Streamlit session state. It does not use LangChain memory classes.

## Learning Outcome

Understand conversational context, session state, and how to build a chatbot that remembers previous messages.
