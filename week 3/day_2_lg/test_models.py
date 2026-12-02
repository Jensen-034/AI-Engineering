import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv(override=True)

# Generator LLM
generator_llm = ChatGroq(
    model=os.getenv("GROQ_GENERATOR_MODEL"),
    temperature=0.2
)

# Evaluator LLM
evaluator_llm = ChatGroq(
    model=os.getenv("GROQ_EVALUATOR_MODEL"),
    temperature=0.2
)

# Test Generator
print("\nTesting Generator LLM...")

generator_response = generator_llm.invoke(
    "Write a Python function to check whether a number is prime."
)

print(generator_response.content)


# Test Evaluator
print("\nTesting Evaluator LLM...")

evaluator_response = evaluator_llm.invoke(
    "Evaluate this statement: A prime number has exactly two positive divisors."
)

print(evaluator_response.content)

print("\nBoth models tested!")