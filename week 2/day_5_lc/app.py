import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent

from tools.calculator import add, subtract, multiply, divide
from tools.knowledge import search_knowledge


load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")


tools = [
    add,
    subtract,
    multiply,
    divide,
    search_knowledge,
]

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=api_key,
)

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=(
        "You are a helpful AI agent. "
        "Use the calculator tools for mathematical calculations. "
        "Use search_knowledge to answer questions about the local "
        "knowledge base. Do not invent search results. "
        "Explain your final answer clearly."
    ),
)


def ask_agent(question: str) -> str:
    result = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    return str(result["messages"][-1].content)


if __name__ == "__main__":
    print("Production AI Agent is ready!")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            answer = ask_agent(question)
            print(f"\nAgent: {answer}\n")
        except Exception as exc:
            print(f"\nRequest failed: {exc}\n")