from pathlib import Path

from langchain.tools import tool


KNOWLEDGE_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "knowledge.txt"
)


@tool
def search_knowledge(query: str) -> str:
    """Search the local knowledge base for information relevant to a query."""

    if not KNOWLEDGE_FILE.exists():
        return "Knowledge base file not found."

    text = KNOWLEDGE_FILE.read_text(encoding="utf-8")
    query_words = set(query.lower().split())

    scored_results = []

    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        paragraph_words = set(
            paragraph.lower().replace(".", "").split()
        )

        score = len(query_words & paragraph_words)

        if score > 0:
            scored_results.append((score, paragraph))

    scored_results.sort(key=lambda item: item[0], reverse=True)

    if not scored_results:
        return "No relevant information found in the knowledge base."

    return "\n\n".join(
        paragraph for score, paragraph in scored_results[:3]
    )