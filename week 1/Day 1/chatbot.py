import os
from dotenv import load_dotenv
from groq import Groq

# Load variables from the .env file
load_dotenv(override=True)

# Read the API key
api_key = os.environ.get("GROQ_API_KEY")

# Create the Groq client
client = Groq(api_key=api_key)

print("My First Groq Chatbot")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Bot: Goodbye!")
        break

    if not question:
        continue

    try:
        response = client.chat.completions.create(
           model="openai/gpt-oss-20b",
            messages=[
                {"role": "user", "content": question}
            ]
        )

        print("Bot:", response.choices[0].message.content, "\n")

    except Exception as error:
        print("Error:", error)
