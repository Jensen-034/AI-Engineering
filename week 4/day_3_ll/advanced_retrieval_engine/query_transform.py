import os
from dotenv import load_dotenv
from llama_index.llms.groq import Groq

load_dotenv()

llm = Groq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY")
)


def transform_query(user_query):

    prompt = f"""
    Rewrite the following user question into a
    concise, search-optimized query.

    Preserve the original intent.
    Include important technical keywords.
    Do not answer the question.
    Return only the rewritten query.

    User question: {user_query}
    """

    response = llm.complete(prompt)

    return response.text.strip()


query = "How does RAG help an LLM answer questions using external data?"

transformed_query = transform_query(query)

print("Original Query:", query)
print("Transformed Query:", transformed_query)