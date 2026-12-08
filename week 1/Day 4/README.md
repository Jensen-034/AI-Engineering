# Day 4 – AI Agents and Tool Integration

This directory contains three Python projects exploring LLM-powered tool
execution, multi-agent workflows, and AI-assisted web search using Groq.

## Projects

### 1. Tool-Calling Calculator
File: `app.py`

An AI-powered calculator that uses Groq's LLM to identify mathematical
operations and execute Python functions.

Features:
- LLM-based tool selection.
- Addition, subtraction, multiplication, and division.
- Function execution through Groq tool calling.
- Division-by-zero handling.

### 2. Multi-Agent AI System
Directory: `multi_tool_agent/`

A multi-agent system in which a coordinator selects specialist agents
and a reviewer combines their outputs.

Agents:
- Coordinator: analyzes the user's request and selects agents.
- Research: retrieves information using the DuckDuckGo Instant Answer API.
- Calculator: extracts and safely evaluates mathematical expressions.
- Coding: assists with programming and debugging.
- Reviewer: combines agent outputs into a final response.

Interfaces:
- `multi_tool_agent/app.py` – command-line application.
- `multi_tool_agent/streamlit_app.py` – Streamlit chat interface.

### 3. AI Search Assistant
Directory: `search_tool/`

An AI assistant that searches the web using Tavily and uses Groq to
summarize the retrieved information.

Features:
- Web search using Tavily.
- AI-generated summaries using Groq.
- Source URLs included in responses.
- Command-line chat interface.

## Architecture

### Tool-Calling Calculator

User Input → Groq LLM → Tool Selection → Python Function Execution
→ Tool Result → Groq LLM → Final Answer

### Multi-Agent System

User Query → Coordinator → Specialist Agent(s) → Reviewer → Final Answer

### AI Search Assistant

User Query → Tavily Web Search → Search Results → Groq LLM
→ Summarized Answer with Sources

## Tech Stack

- Python 3.8+
- Groq API
- OpenAI-compatible tool calling
- Streamlit
- Tavily Search API
- DuckDuckGo Instant Answer API
- Python AST-based arithmetic evaluation

## Project Structure

```text
Day 4/
├── app.py
├── multi_tool_agent/
│   ├── app.py
│   └── streamlit_app.py
├── search_tool/
│   └── app.py
├── requirements.txt
├── .gitignore
└── README.md
