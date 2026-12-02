
import streamlit as st
from app import run_multi_agent, MODEL

st.set_page_config(
    page_title="Multi-Agent AI System",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multi-Agent AI System")
st.caption("Powered by Groq | Coordinator, Research, Calculator, Coding and Reviewer")

with st.sidebar:
    st.header("System Information")
    st.success("Groq API")
    st.code(MODEL)
    st.markdown(
        """
        **Available agents**
        - 🎯 Coordinator
        - 🔎 Research
        - 🧮 Calculator
        - 💻 Coding
        - ✅ Reviewer
        """
    )

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept a new question.
question = st.chat_input("Ask your multi-agent AI system...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Agents are working on your question..."):
            try:
                answer = run_multi_agent(question)
                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:
                st.error("Something went wrong: {}".format(error))
