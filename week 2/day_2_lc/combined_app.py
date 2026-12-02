
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

load_dotenv()

model = ChatGroq(
    model=os.environ["GROQ_MODEL"],
    temperature=0
)

parser = StrOutputParser()

# Step 1: Generate a technical explanation
technical_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} technically in 4 sentences."
)
technical_chain = technical_prompt | model | parser

# Step 2: Simplify the technical explanation
simple_prompt = ChatPromptTemplate.from_template(
    "Simplify this explanation for a beginner:\n\n{text}"
)
simple_chain = simple_prompt | model | parser

# Sequential workflow
sequential_chain = (
    technical_chain
    | RunnableLambda(lambda text: {"text": text})
    | simple_chain
)

# Parallel branch A: Explanation
explanation_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 3 simple sentences."
)
explanation_chain = explanation_prompt | model | parser

# Parallel branch B: Advantages
advantages_prompt = ChatPromptTemplate.from_template(
    "List 3 advantages of {topic}."
)
advantages_chain = advantages_prompt | model | parser

parallel_chain = RunnableParallel(
    explanation=explanation_chain,
    advantages=advantages_chain
)

# Combined workflow
workflow = RunnableParallel(
    simplified_explanation=sequential_chain,
    additional_information=parallel_chain
)

topic = input("Enter a topic: ")

result = workflow.invoke({"topic": topic})

print("\n=== Simplified Technical Explanation ===")
print(result["simplified_explanation"])

print("\n=== Additional Information ===")
print("Explanation:")
print(result["additional_information"]["explanation"])

print("\nAdvantages:")
print(result["additional_information"]["advantages"])
