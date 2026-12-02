
import os
import operator
import time

import streamlit as st

from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")


# LLM for research agents
llm = ChatGroq(
    model=MODEL,
    temperature=0.2,
    max_tokens=400,
    api_key=GROQ_API_KEY
)

# LLM for final report
report_llm = ChatGroq(
    model=MODEL,
    temperature=0.2,
    max_tokens=1000,
    api_key=GROQ_API_KEY
)


# ==================================================
# 2. SHARED STATE
# ==================================================

class ResearchState(TypedDict):
    topic: str
    tasks: list[str]

    # Reducer combines parallel agent findings
    findings: Annotated[list[str], operator.add]

    final_report: str


# Individual task input received by each parallel agent
class ResearchTask(TypedDict):
    topic: str
    task: str


# ==================================================
# 3. RESEARCH COORDINATOR
# ==================================================

def research_coordinator(state: ResearchState):

    topic = state["topic"]

    tasks = [
        f"Research the fundamentals and core concepts of {topic}",
        f"Research the real-world applications of {topic}",
        f"Research the advantages and benefits of {topic}",
        f"Research the challenges and limitations of {topic}"
    ]

    print("\n[COORDINATOR] Research tasks created.")

    for i, task in enumerate(tasks, 1):
        print(f"Task {i}: {task}")

    return {
        "tasks": tasks
    }


# ==================================================
# 4. FAN-OUT USING SEND API
# ==================================================

def distribute_tasks(state: ResearchState):

    print("\n[COORDINATOR] Distributing tasks to agents...")

    return [
        Send(
            "research_agent",
            {
                "topic": state["topic"],
                "task": task
            }
        )
        for task in state["tasks"]
    ]


# ==================================================
# 5. PARALLEL RESEARCH AGENT
# ==================================================

def research_agent(state: ResearchTask):

    task = state["task"]

    print(f"\n[AGENT STARTED] {task}")

    prompt = f"""
    You are an AI research assistant.

    Research topic: {state['topic']}

    Assigned task: {task}

    Instructions:
    1. Provide accurate and informative findings.
    2. Explain important concepts clearly.
    3. Include relevant examples.
    4. Keep your response between 150 and 200 words.
    5. Avoid unnecessary explanations.
    6. Do not invent statistics or references.
    7. Focus only on your assigned task.

    Return your research findings.
    """

    response = llm.invoke(prompt)

    finding = (
        f"RESEARCH TASK: {task}\n\n"
        f"FINDINGS:\n{response.content}"
    )

    print(f"\n[AGENT COMPLETED] {task}")

    return {
        "findings": [finding]
    }


# ==================================================
# 6. FAN-IN / REPORT GENERATOR
# ==================================================

def report_generator(state: ResearchState):

    print("\n[REPORT GENERATOR] Combining research findings...")

    research_results = "\n\n".join(state["findings"])

    prompt = f"""
    You are a professional research report generator.

    Research topic: {state['topic']}

    Research findings:
    {research_results}

    Create a structured research report containing:

    1. Introduction
    2. Fundamentals and Core Concepts
    3. Real-world Applications
    4. Advantages and Benefits
    5. Challenges and Limitations
    6. Conclusion

    Use clear headings and informative explanations.
    Base your report on the supplied research findings.
    Do not invent unsupported facts.
    """

    response = report_llm.invoke(prompt)

    print("\n[REPORT GENERATOR] Report completed.")

    return {
        "final_report": response.content
    }


# ==================================================
# 7. BUILD LANGGRAPH WORKFLOW
# ==================================================

builder = StateGraph(ResearchState)

builder.add_node(
    "research_coordinator",
    research_coordinator
)

builder.add_node(
    "research_agent",
    research_agent
)

builder.add_node(
    "report_generator",
    report_generator
)

# Entry point
builder.add_edge(
    START,
    "research_coordinator"
)

# Dynamic fan-out
builder.add_conditional_edges(
    "research_coordinator",
    distribute_tasks
)

# Fan-in: wait for the parallel agent executions
builder.add_edge(
    "research_agent",
    "report_generator"
)

# Final node
builder.add_edge(
    "report_generator",
    END
)

graph = builder.compile()


# ==================================================
# 8. STREAMING EXECUTION
# ==================================================

def execute_research(topic):

    initial_state = {
        "topic": topic,
        "tasks": [],
        "findings": [],
        "final_report": ""
    }

    updates_log = []
    values_log = []

    latest_state = None

    start_time = time.time()

    print("\n======================================")
    print("      PARALLEL RESEARCH AGENT")
    print("======================================")

    print("\n========== UPDATES STREAMING ==========")

    print("\n========== VALUES STREAMING ==========")

    # Both modes are observed in one execution
    for mode, chunk in graph.stream(
        initial_state,
        stream_mode=["updates", "values"]
    ):

        if mode == "updates":

            print("\n--- NODE UPDATE ---")
            print(chunk)

            updates_log.append(chunk)

        elif mode == "values":

            print("\n--- COMPLETE SHARED STATE ---")
            print(chunk)

            values_log.append(chunk)
            latest_state = chunk

    elapsed = time.time() - start_time

    print("\n========== EXECUTION COMPLETED ==========")

    return latest_state, updates_log, values_log, elapsed


# ==================================================
# 9. STREAMLIT USER INTERFACE
# ==================================================

st.set_page_config(
    page_title="Parallel Research Agent",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Parallel Research Agent")

st.write(
    "Research a topic using multiple parallel AI agents "
    "powered by LangGraph and Groq."
)

st.caption(
    "Fan-out / Fan-in | Parallel Execution | "
    "Updates Streaming | Values Streaming"
)

topic = st.text_input(
    "Enter your research topic",
    placeholder="Example: Artificial Intelligence"
)


# ==================================================
# 10. EXECUTE APPLICATION
# ==================================================

if st.button("Start Research", type="primary"):

    if not topic.strip():

        st.warning("Please enter a research topic.")

    else:

        try:

            with st.spinner("Executing parallel research..."):

                final_state, updates, values, elapsed = (
                    execute_research(topic.strip())
                )

            if final_state is None:

                st.error("No final state was returned.")

            else:

                st.success("Research completed successfully!")

                # ----------------------------------
                # EXECUTION TIME
                # ----------------------------------

                st.metric(
                    "Total Execution Time",
                    f"{elapsed:.2f} seconds"
                )

                # ----------------------------------
                # FINAL RESEARCH REPORT
                # ----------------------------------

                st.subheader("📄 Final Research Report")

                st.markdown(
                    final_state["final_report"]
                )

                # ----------------------------------
                # INDIVIDUAL RESEARCH FINDINGS
                # ----------------------------------

                with st.expander(
                    "🔍 View Individual Research Findings"
                ):

                    for i, finding in enumerate(
                        final_state["findings"], 1
                    ):

                        st.markdown(
                            f"### Research Agent {i}"
                        )

                        st.write(finding)

                        st.divider()

                # ----------------------------------
                # UPDATES STREAMING
                # ----------------------------------

                st.subheader("📡 Updates Streaming")

                st.caption(
                    "Individual node outputs returned during execution."
                )

                for i, update in enumerate(updates, 1):

                    with st.expander(f"Node Update {i}"):

                        st.json(update)

                # ----------------------------------
                # VALUES STREAMING
                # ----------------------------------

                st.subheader("📊 Complete Shared State History")

                st.caption(
                    "Entire shared state after each graph super-step."
                )

                for i, state in enumerate(values, 1):

                    with st.expander(f"State Snapshot {i}"):

                        st.json(state)

                # ----------------------------------
                # FINAL SHARED STATE
                # ----------------------------------

                with st.expander("📦 View Final Shared State"):

                    st.json(final_state)

        except Exception as e:

            st.error(f"Research failed: {e}")

            st.exception(e)
