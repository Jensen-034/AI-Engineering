
import uuid
import streamlit as st

from langgraph.types import Command
from app import graph


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Human Approved AI Workflow",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Human-Approved AI Workflow")
st.caption("AI Content Generation with Human-in-the-Loop")


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

if "workflow_result" not in st.session_state:
    st.session_state.workflow_result = None

if "workflow_config" not in st.session_state:
    st.session_state.workflow_config = None

if "workflow_started" not in st.session_state:
    st.session_state.workflow_started = False


# ==========================================
# USER INPUT
# ==========================================

st.subheader("Generate Content")

user_input = st.text_area(
    "Enter your content request:",
    placeholder="Generate a LinkedIn post about Agentic AI...",
    height=120
)


# ==========================================
# START WORKFLOW
# ==========================================

if st.button("Generate Content", type="primary"):

    if not user_input.strip():
        st.warning("Please enter a content request.")

    else:
        thread_id = str(uuid.uuid4())

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        initial_state = {
            "user_input": user_input,
            "generated_content": "",
            "evaluation": "",
            "approval_status": "",
            "human_feedback": "",
            "final_output": ""
        }

        with st.spinner("AI is generating content..."):

            result = graph.invoke(
                initial_state,
                config=config
            )

        st.session_state.workflow_config = config
        st.session_state.workflow_result = result
        st.session_state.workflow_started = True

        st.rerun()


# ==========================================
# HUMAN APPROVAL SECTION
# ==========================================

if st.session_state.workflow_started:

    result = st.session_state.workflow_result
    config = st.session_state.workflow_config

    # Check whether graph is interrupted

    if "__interrupt__" in result:

        interrupt_data = result["__interrupt__"][0].value

        st.divider()
        st.subheader("📝 Human Review Required")

        st.info("The AI workflow is paused. Please review the generated content.")

        st.markdown("### Generated Content")
        st.markdown(interrupt_data["generated_content"])

        st.markdown("### AI Evaluation")
        st.write(interrupt_data["evaluation"])

        st.divider()

        st.markdown("### Human Decision")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("✅ Approve", use_container_width=True):

                with st.spinner("Finalizing content..."):

                    updated_result = graph.invoke(
                        Command(
                            resume={
                                "decision": "approved",
                                "feedback": ""
                            }
                        ),
                        config=config
                    )

                st.session_state.workflow_result = updated_result
                st.rerun()

        with col2:
            if st.button("❌ Reject", use_container_width=True):

                st.session_state.show_feedback = True

        if st.session_state.get("show_feedback", False):

            feedback = st.text_area(
                "Why are you rejecting this content?",
                placeholder="Make the content more professional..."
            )

            if st.button("Submit Feedback"):

                if not feedback.strip():
                    st.warning("Please provide improvement feedback.")

                else:
                    with st.spinner("Regenerating content..."):

                        updated_result = graph.invoke(
                            Command(
                                resume={
                                    "decision": "rejected",
                                    "feedback": feedback
                                }
                            ),
                            config=config
                        )

                    st.session_state.workflow_result = updated_result
                    st.session_state.show_feedback = False
                    st.rerun()

    # ======================================
    # FINAL OUTPUT
    # ======================================

    else:

        st.divider()

        st.success("Workflow completed successfully!")

        st.subheader("Final Approved Content")

        st.markdown(result["final_output"])

        st.balloons()

        if st.button("Start New Workflow"):

            st.session_state.workflow_result = None
            st.session_state.workflow_config = None
            st.session_state.workflow_started = False
            st.session_state.show_feedback = False

            st.rerun()
