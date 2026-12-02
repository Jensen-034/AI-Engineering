
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

# Load environment variables
load_dotenv()

# Initialize the Groq model
model = ChatGroq(
    model=os.environ["GROQ_MODEL"],
    temperature=0
)

parser = StrOutputParser()

# Chain A: Explain the topic
explanation_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 3 simple sentences."
)

explanation_chain = explanation_prompt | model | parser

# Chain B: List advantages
advantages_prompt = ChatPromptTemplate.from_template(
    "List 3 important advantages of {topic}."
)

advantages_chain = advantages_prompt | model | parser

# Run both chains in parallel
parallel_workflow = RunnableParallel(
    explanation=explanation_chain,
    advantages=advantages_chain
)

# Get user input
topic = input("Enter a topic: ")

# Execute both branches
result = parallel_workflow.invoke({"topic": topic})

print("\n--- Explanation ---")
print(result["explanation"])

print("\n--- Advantages ---")
print(result["advantages"])
