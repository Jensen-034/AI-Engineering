
from retrieval import search_pdf
from llm import generate_answer


def ask_pdf(question):
    # Step 1: Retrieve relevant passages
    results = search_pdf(question, top_k=3)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    if not documents:
        return "No relevant passages were found.", []

    # Step 2: Build context with source page numbers
    context_parts = []

    for document, metadata in zip(documents, metadatas):
        context_parts.append(
            "PDF page {}:\n{}".format(
                metadata["page"], document
            )
        )

    context = "\n\n".join(context_parts)

    # Step 3: Generate an answer using Groq
    answer = generate_answer(question, context)

    # Return answer and source pages
    source_pages = sorted(
        set(metadata["page"] for metadata in metadatas)
    )

    return answer, source_pages


if __name__ == "__main__":
    while True:
        question = input(
            "\nAsk a question about your PDF (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("Chatbot stopped.")
            break

        if not question:
            print("Please enter a question.")
            continue

        answer, pages = ask_pdf(question)

        print("\nAnswer:")
        print(answer)

        if pages:
            print("\nSource PDF pages:", pages)
