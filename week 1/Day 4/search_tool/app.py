
import os
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

# Load API keys from .env
load_dotenv()

# Initialize clients
groq_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

if not groq_api_key or not tavily_api_key:
    raise ValueError(
        "Missing API keys. Check your .env file."
    )

groq_client = Groq(api_key=groq_api_key)
tavily_client = TavilyClient(api_key=tavily_api_key)


# Search tool
def search_web(query: str) -> str:
    """Search the internet using Tavily."""

    response = tavily_client.search(
        query=query,
        max_results=5
    )

    results = response.get("results", [])

    if not results:
        return "No search results found."

    output = []

    for result in results:
        title = result.get("title", "No title")
        url = result.get("url", "No URL")
        content = result.get("content", "No content")

        output.append(
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Content: {content}"
        )

    return "\n\n".join(output)


# AI assistant
def run_agent(query: str) -> str:
    # Step 1: Search the web
    search_results = search_web(query)

    # Step 2: Send results to Groq
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI search assistant. "
                    "Answer the user's question using the "
                    "provided web search results. "
                    "Summarize the information clearly. "
                    "Include relevant source URLs. "
                    "If the results are insufficient, "
                    "say so instead of inventing facts."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n\n"
                    f"Web search results:\n{search_results}"
                )
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content or (
        "The AI assistant returned an empty response."
    )


# Main program
if __name__ == "__main__":
    print("=== AI Search Assistant ===")
    print("Ask any question to search the web.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()

        if query.lower() == "exit":
            print("Goodbye!")
            break

        if not query:
            continue

        try:
            print("\nSearching the web...")
            answer = run_agent(query)
            print(f"\nAssistant: {answer}\n")

        except Exception as e:
            print(f"\nError: {e}\n")
