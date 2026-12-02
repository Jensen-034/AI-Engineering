
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# Load the API key from .env
load_dotenv(override=True)

api_key = os.environ.get("GROQ_API_KEY")

st.set_page_config(
    page_title="Groq AI Chatbot",
    page_icon="🤖"
)

st.title("🤖 My Groq AI Chatbot")
st.caption("Powered by Python, Streamlit and Groq")

if not api_key:
    st.error("API key not found. Check your .env file.")
    st.stop()

client = Groq(api_key=api_key)

# Store conversation history for this session
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept a new question
if prompt := st.chat_input("Ask me anything..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a helpful AI assistant."
                        }
                    ] + st.session_state.messages
                )

                answer = response.choices[0].message.content

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:
                st.error(f"Request failed: {error}")
