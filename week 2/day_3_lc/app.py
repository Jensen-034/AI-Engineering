
import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"

st.set_page_config(
    page_title="AI Memory Chatbot",
    page_icon="🤖"
)

st.title("🤖 Groq AI Memory Chatbot")
st.caption("A conversational chatbot with buffer memory")

if not API_KEY:
    st.error("GROQ_API_KEY not found. Check your .env file.")
    st.stop()


def generate_response(messages):
    try:
        response = requests.post(
            URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": MODEL,
                "messages": messages,
                "temperature": 0.5,
                "max_tokens": 500
            },
            timeout=(10, 45)
        )

        if not response.ok:
            st.error(
                "Groq API error: "
                + str(response.status_code)
                + " - "
                + response.text
            )
            return None

        data = response.json()
        return data["choices"][0]["message"]["content"]

    except requests.RequestException as error:
        st.error("Request failed: " + str(error))
        return None


# Initialize conversation memory
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant. Remember details "
                "from the conversation history and use them to answer "
                "follow-up questions. Keep answers clear and concise."
            )
        }
    ]

# Clear chat button
if st.button("🗑️ Clear conversation"):
    st.session_state.messages = [
        st.session_state.messages[0]
    ]
    st.rerun()

# Display previous messages
for message in st.session_state.messages:
    if message["role"] in ("user", "assistant"):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# Accept new user input
user_input = st.chat_input("Ask me anything...")

if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = generate_response(
                st.session_state.messages
            )

        if answer:
            st.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
        else:
            st.session_state.messages.pop()
