# Day 2 - Sequential and Parallel Chains

## Overview

This project demonstrates how to build multi-step LLM workflows
using LangChain Expression Language (LCEL) and Groq.

It contains three applications demonstrating sequential execution,
parallel execution, and combined workflows.

## Technologies Used

- Python
- LangChain Core
- LangChain Groq
- Groq API
- python-dotenv

## Concepts Covered

1. Sequential Chains
2. Parallel Chains
3. RunnableParallel
4. RunnableLambda
5. LCEL (LangChain Expression Language)
6. Prompt Templates
7. Environment Variable Configuration

## Project Structure

day_2_lc/
├── app.py
├── combined_app.py
├── parallel_app.py
├── README.md
├── requirements.txt
├── .gitignore
└── .env

## Applications

### 1. app.py - Sequential Chain

- Accepts a topic from the user.
- Generates a technical explanation.
- Passes the generated explanation to another chain.
- Rewrites the explanation in beginner-friendly language.

Workflow:

User Input -> Technical Explanation -> Beginner Explanation

### 2. parallel_app.py - Parallel Chain

- Accepts a topic from the user.
- Generates a simple explanation.
- Generates three advantages independently.
- Executes both chains using RunnableParallel.

Workflow:

                 |-> Explanation Chain --|
User Input ------|                        |--> Combined Output
                 |-> Advantages Chain ---|

### 3. combined_app.py - Combined Workflow

Combines sequential and parallel execution.

- Generates a technical explanation.
- Simplifies the technical explanation.
- Simultaneously generates additional information:
  - A simple explanation.
  - Three advantages.
- Combines the results into a structured output.

## Setup Instructions

### 1. Create a virtual environment

python -m venv venv

### 2. Activate the environment

Linux/macOS:
source venv/bin/activate

Windows:
venv\Scripts\activate

### 3. Install dependencies

pip install -r requirements.txt

### 4. Configure environment variables

Create a .env file:

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model

Get your API key from:
https://console.groq.com/keys

Use a model currently supported by your Groq account.

### 5. Run the applications

Sequential chain:
python app.py

Parallel chain:
python parallel_app.py

Combined workflow:
python combined_app.py

## Learning Outcomes

- Understand sequential LLM execution.
- Execute independent chains in parallel.
- Use RunnableParallel to combine multiple outputs.
- Use RunnableLambda to transform intermediate results.
- Build reusable multi-step workflows using LCEL.

## Future Improvements

- Add conversation memory.
- Add Streamlit interfaces.
- Implement error handling and input validation.
- Measure execution time for sequential and parallel workflows.
