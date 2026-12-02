
import streamlit as st

from app import run_workflow


# ======================================
# PAGE CONFIGURATION
# ======================================

st.set_page_config(
    page_title="Self-Correcting AI",
    page_icon="🤖",
    layout="wide"
)


# ======================================
# HEADER
# ======================================

st.title("🤖 Self-Correcting AI Workflow")

st.markdown(
    """
    Generate, evaluate, reflect, and improve AI responses
    using LangGraph and Groq.
    """
)

st.divider()


# ======================================
# SIDEBAR
# ======================================

st.sidebar.header("Workflow Settings")

max_iterations = st.sidebar.slider(
    "Maximum Attempts",
    min_value=1,
    max_value=5,
    value=3
)

st.sidebar.info(
    "The workflow will stop when the response "
    "is approved or the maximum attempts are reached."
)


# ======================================
# USER INPUT
# ======================================

st.subheader("Enter Your Task")

task = st.text_area(
    "What would you like the AI to do?",
    placeholder=(
        "Example: Write a Python function to "
        "check whether a number is prime."
    ),
    height=150
)


# ======================================
# RUN WORKFLOW
# ======================================

if st.button("🚀 Generate Response", type="primary"):

    if not task.strip():

        st.warning("Please enter a task first.")

    else:

        try:

            with st.spinner(
                "Running Self-Correcting AI Workflow..."
            ):

                result = run_workflow(
                    task,
                    max_iterations
                )

            st.success("Workflow execution completed!")

            st.divider()

            # ==================================
            # METRICS
            # ==================================

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Evaluation Score",
                f"{result['score']}/10"
            )

            col2.metric(
                "Generation Attempts",
                result["iteration"]
            )

            col3.metric(
                "Final Status",
                result["status"].replace("_", " ").title()
            )

            st.divider()

            # ==================================
            # FINAL RESPONSE
            # ==================================

            st.subheader("📝 Final Generated Response")

            st.markdown(result["generation"])

            # ==================================
            # FEEDBACK
            # ==================================

            with st.expander("View Evaluation Feedback"):

                st.write(result["feedback"])

            # ==================================
            # WORKFLOW STATUS
            # ==================================

            if result["status"] == "approved":

                st.success(
                    "The generated response was approved!"
                )

            else:

                st.warning(
                    "Maximum attempts reached. "
                    "The response may require further improvement."
                )

        except Exception as error:

            st.error(f"Workflow failed: {error}")


# ======================================
# FOOTER
# ======================================

st.divider()

st.caption(
    "Built with Python | LangGraph | LangChain-Groq | Streamlit"
)
