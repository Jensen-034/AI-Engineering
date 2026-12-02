
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing from .env")


# ==========================================
# 2. INITIALIZE LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7
)


# ==========================================
# 3. DEFINE WORKFLOW STATE
# ==========================================

class WorkflowState(TypedDict):
    user_input: str
    generated_content: str
    evaluation: str
    approval_status: str
    human_feedback: str
    final_output: str


# ==========================================
# 4. CONTENT GENERATION NODE
# ==========================================

def generate_content(state: WorkflowState):

    print("\n--- GENERATION NODE ---")

    user_request = state["user_input"]
    feedback = state.get("human_feedback", "")

    prompt = f"""
    Create professional and engaging content.

    User Request: {user_request}

    Additional Human Feedback: {feedback}

    Generate high-quality content based on the request.
    """

    response = llm.invoke([
        SystemMessage(
            content="You are a professional content writer."
        ),
        HumanMessage(content=prompt)
    ])

    generated_content = response.content

    print("Content generated successfully!")

    return {
        "generated_content": generated_content,
        "human_feedback": ""
    }


# ==========================================
# 5. CONTENT EVALUATION NODE
# ==========================================

def evaluate_content(state: WorkflowState):

    print("\n--- EVALUATION NODE ---")

    content = state["generated_content"]

    response = llm.invoke([
        SystemMessage(
            content="You are a strict content quality evaluator."
        ),
        HumanMessage(
            content=f"""
            Evaluate the following content based on:
            1. Accuracy
            2. Clarity
            3. Relevance
            4. Professional quality

            Content:
            {content}

            Give a brief evaluation.
            """
        )
    ])

    evaluation = response.content

    print("Evaluation completed!")

    return {
        "evaluation": evaluation
    }


# ==========================================
# 6. HUMAN APPROVAL NODE
# ==========================================

def human_approval(state: WorkflowState):

    print("\n--- HUMAN APPROVAL NODE ---")

    human_response = interrupt({
        "generated_content": state["generated_content"],
        "evaluation": state["evaluation"],
        "message": "Please approve or reject the generated content."
    })

    if isinstance(human_response, str):
        approval_status = human_response.strip().lower()
        feedback = ""
    else:
        approval_status = str(
            human_response.get("decision", "")
        ).strip().lower()

        feedback = str(
            human_response.get("feedback", "")
        ).strip()

    if approval_status not in ["approved", "rejected"]:
        raise ValueError("Decision must be approved or rejected.")

    print(f"Human decision: {approval_status}")

    return {
        "approval_status": approval_status,
        "human_feedback": feedback
    }


# ==========================================
# 7. CONDITIONAL ROUTING
# ==========================================

def approval_router(state: WorkflowState):

    if state["approval_status"] == "approved":
        return "approved"

    return "rejected"


# ==========================================
# 8. FINAL OUTPUT NODE
# ==========================================

def finalize_content(state: WorkflowState):

    print("\n--- FINAL OUTPUT NODE ---")

    print("Content approved successfully!")

    return {
        "final_output": state["generated_content"]
    }


# ==========================================
# 9. BUILD LANGGRAPH WORKFLOW
# ==========================================

builder = StateGraph(WorkflowState)

builder.add_node("generate", generate_content)
builder.add_node("evaluate", evaluate_content)
builder.add_node("human_approval", human_approval)
builder.add_node("finalize", finalize_content)

builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
builder.add_edge("evaluate", "human_approval")

builder.add_conditional_edges(
    "human_approval",
    approval_router,
    {
        "approved": "finalize",
        "rejected": "generate"
    }
)

builder.add_edge("finalize", END)


# ==========================================
# 10. CHECKPOINTING
# ==========================================

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# ==========================================
# 11. RUN WORKFLOW
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print(" HUMAN-APPROVED AI WORKFLOW")
    print("================================")

    user_request = input("\nEnter your content request: ")

    config = {
        "configurable": {
            "thread_id": "content_workflow_001"
        }
    }

    initial_state = {
        "user_input": user_request,
        "generated_content": "",
        "evaluation": "",
        "approval_status": "",
        "human_feedback": "",
        "final_output": ""
    }

    result = graph.invoke(initial_state, config=config)

    # Handle human approval and rejection
    while "__interrupt__" in result:

        interrupt_data = result["__interrupt__"][0].value

        print("\n================================")
        print(" CONTENT FOR HUMAN REVIEW")
        print("================================")

        print("\nGenerated Content:\n")
        print(interrupt_data["generated_content"])

        print("\nEvaluation:\n")
        print(interrupt_data["evaluation"])

        decision = input(
            "\nApprove or Reject? (approved/rejected): "
        ).strip().lower()

        if decision == "approved":
            resume_value = {
                "decision": "approved",
                "feedback": ""
            }

        elif decision == "rejected":
            feedback = input(
                "Enter your improvement feedback: "
            )

            resume_value = {
                "decision": "rejected",
                "feedback": feedback
            }

        else:
            print("Invalid decision. Please try again.")
            continue

        result = graph.invoke(
            Command(resume=resume_value),
            config=config
        )

    print("\n================================")
    print(" WORKFLOW COMPLETED")
    print("================================")

    print("\nFinal Output:\n")
    print(result["final_output"])
