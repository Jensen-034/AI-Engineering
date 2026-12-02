import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGroq(
    model=os.environ.get("GROQ_MODEL", "YOUR_SUPPORTED_GROQ_MODEL"),
    temperature=0
)

parser = StrOutputParser()

# Step 1: Generate a technical explanation
explanation_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} technically in 4 sentences."
)

explanation_chain = explanation_prompt | model | parser

# Step 2: Simplify the previous output
simple_prompt = ChatPromptTemplate.from_template(
    "Rewrite this explanation for a beginner using simple words:\n\n{text}"
)

simple_chain = simple_prompt | model | parser

# Connect both steps sequentially
workflow = (
    explanation_chain
    | (lambda text: {"text": text})
    | simple_chain
)

topic = input("Enter a topic: ")

result = workflow.invoke({"topic": topic})

print("\n=== Final Result ===")
print(result)