
# Day 1 - Groq AI Chatbot

## Overview
A beginner-friendly Generative AI project built using Python and Groq API. This project demonstrates how to integrate Large Language Models (LLMs) into Python applications through both CLI and Streamlit interfaces.

## Practical Labs
- Groq API setup
- First AI chatbot
- Temperature and max_tokens experimentation

## Features
- CLI-based AI chatbot
- Streamlit-based chatbot interface
- LLM integration using Groq API
- Conversation history using Streamlit session state
- Environment variable management
- API error handling

## Technologies Used
- Python
- Groq API
- Streamlit
- Python-dotenv
- GPT-OSS-20B

## Project Structure

```text
Day-1/
├── app.py
├── chatbot.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup and Installation

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file and configure your Groq API key:

```env
GROQ_API_KEY=your_api_key
```

## Run the CLI Chatbot

```bash
python chatbot.py
```

## Run the Streamlit Chatbot

```bash
streamlit run app.py
```

## Learning Outcomes
- Understanding LLM API integration.
- Working with Groq API.
- Building CLI and web-based chatbots.
- Managing environment variables.
- Maintaining conversation history.
- Experimenting with LLM generation parameters.

## Author
Jensen Joseph
