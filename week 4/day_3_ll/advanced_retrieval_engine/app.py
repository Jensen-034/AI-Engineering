import streamlit as st
import pipeline

st.set_page_config(
    page_title="Advanced Retrieval Engine",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 Advanced Retrieval Engine")
st.caption("Hybrid Search | Metadata Filtering | Reranking | Query Transformation")

st.divider()

question = st.text_input(
    "Ask a technical question",
    placeholder="Example: How does RAG help an LLM?"
)

if st.button("Search and Generate Answer", type="primary", disabled=not question.strip()):

    with st.spinner("Retrieving and reranking relevant documents..."):
        results = pipeline.retrieve_documents(question)

    if results:
        with st.spinner("Generating answer..."):
            answer = pipeline.generate_answer(question, results)

        st.subheader("Generated Answer")
        st.write(answer)

        st.divider()
        st.subheader("Retrieved Sources")

        for i, result in enumerate(results, start=1):
            metadata = result.node.metadata

            with st.expander(
                f"{i}. {metadata.get('file_name', 'Unknown source')}"
            ):
                st.write("Category:", metadata.get("category", "N/A"))
                st.write("Department:", metadata.get("department", "N/A"))
                st.write("Reranker Score:", result.score)
                st.write("Content:")
                st.write(result.node.text)

    else:
        st.warning("No relevant documents found.")