
import streamlit as st
from app import ask_agent

st.set_page_config(
    page_title="Production AI Agent",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Production AI Agent")
st.caption("Powered by Groq, LangChain and custom tools")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept a new question
if prompt := st.chat_input("Ask your AI agent anything..."):
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking..."):
            try:
                answer = ask_agent(prompt)
                st.markdown(answer)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception:
                st.error(
                    "The agent request failed. "
                    "Check the terminal logs and API configuration."
                )
