
import os
import base64

from typing import Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from langgraph.graph import StateGraph, START, END


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv(override=True)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing in .env")

# Text model
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0,
    api_key=api_key
)

# Vision model
vision_llm = ChatGroq(
    model=os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
    temperature=0,
    api_key=api_key
)


# ==========================================
# 2. MANAGER DECISION SCHEMA
# ==========================================

class ManagerDecision(BaseModel):

    agent: Literal[
        "claim_verification",
        "source_credibility",
        "image_verification",
        "unsupported"
    ] = Field(description="Selected specialist agent")

    reasoning: str = Field(description="Reason for agent selection")

    task: str = Field(description="Task assigned to specialist")


# ==========================================
# 3. MANAGER AGENT
# ==========================================

MANAGER_PROMPT = """
You are the Manager Agent of an AI Fake News Investigator.

Your responsibility is to select exactly ONE specialist.

AVAILABLE SPECIALISTS:

1. claim_verification:
   Investigates factual claims.

2. source_credibility:
   Evaluates news publishers and websites.

3. image_verification:
   Investigates image authenticity and misleading image context.

4. unsupported:
   Requests outside the capabilities of the specialists.

RULES:

- Select exactly one specialist.
- Do not perform the investigation yourself.
- Do not invent information.
- If an actual image is attached, select image_verification.
- Provide a clear task for the selected specialist.
- Do not force unrelated requests into a category.
"""

manager_prompt = ChatPromptTemplate.from_messages([
    ("system", MANAGER_PROMPT),
    (
        "human",
        """
        User request: {user_input}

        Is an actual image attached? {has_image}
        """
    )
])

manager_chain = (
    manager_prompt
    | llm.with_structured_output(ManagerDecision)
)


# ==========================================
# 4. SPECIALIST CHAIN CREATION
# ==========================================

def create_specialist_chain(system_prompt):

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{task}")
    ])

    return prompt | llm


# ==========================================
# 5. CLAIM VERIFICATION AGENT
# ==========================================

claim_verification_chain = create_specialist_chain("""
You are a Claim Verification Specialist.

Investigate factual claims.

Analyze:
1. What exactly is being claimed?
2. What evidence would support it?
3. What evidence could contradict it?
4. What is the most reasonable verdict?

Possible verdicts:
- TRUE
- FALSE
- MISLEADING
- UNVERIFIED

Provide:
- Claim
- Explanation
- Evidence required
- Verdict
- Limitations

Never invent sources or evidence.
Clearly distinguish existing knowledge from verified evidence.
If you cannot establish the truth, use UNVERIFIED.
""")


# ==========================================
# 6. SOURCE CREDIBILITY AGENT
# ==========================================

source_credibility_chain = create_specialist_chain("""
You are a Source Credibility Specialist.

Evaluate the reliability of news publishers and websites.

Analyze:
1. Publisher transparency
2. Author identification
3. Editorial standards
4. Evidence and citations
5. Potential conflicts of interest
6. Corrections and accountability

Provide:
- Source being evaluated
- Credibility indicators
- Potential warning signs
- Overall assessment
- Limitations

Do not invent publisher history or reputation.
State when more information is required.
""")


# ==========================================
# 7. IMAGE VERIFICATION AGENT
# ==========================================

IMAGE_SYSTEM_PROMPT = """
You are an Image Verification Specialist.

You receive an actual image and an investigation request.

Analyze:

1. Visible objects and events.
2. Visual inconsistencies.
3. Lighting and shadow inconsistencies.
4. Unusual proportions and object boundaries.
5. Possible manipulation indicators.
6. Whether the image supports the user's description.
7. Additional verification methods required.

Your report must include:

- Image description
- Observed visual details
- Potential warning signs
- Assessment
- Additional verification required
- Limitations

IMPORTANT:

- Do not automatically assume an image is fake.
- Do not claim definitive forensic verification.
- Do not invent the image's location, date, or origin.
- Visual inspection alone cannot establish image authenticity.
- Clearly distinguish observations from assumptions.
"""


# Fallback chain for text-only image questions
image_text_chain = create_specialist_chain("""
You are an Image Verification Specialist.

The user has not uploaded an actual image.

Explain what information or visual evidence would be
needed to investigate the described image.

Do not pretend that you inspected an image.
Clearly mention that actual image input is required.
""")


# ==========================================
# 8. FINAL MANAGER
# ==========================================

FINAL_MANAGER_PROMPT = """
You are the Final Manager of an AI Fake News Investigator.

You receive the original request, selected specialist,
and investigation result.

Prepare a clear final investigation report.

REPORT STRUCTURE:

1. Investigation Request
2. Selected Specialist
3. Investigation Findings
4. Final Assessment
5. Limitations

RULES:

- Preserve the specialist's findings.
- Do not invent evidence or sources.
- Do not claim internet searches were performed
  unless search results were actually provided.
- Clearly mention uncertainty.
- Do not present visual observations as forensic proof.
"""

final_manager_prompt = ChatPromptTemplate.from_messages([
    ("system", FINAL_MANAGER_PROMPT),
    (
        "human",
        """
        Original Request:
        {user_input}

        Selected Specialist:
        {selected_agent}

        Specialist Result:
        {specialist_result}

        Prepare the final investigation report.
        """
    )
])

final_manager_chain = final_manager_prompt | llm


# ==========================================
# 9. SHARED STATE
# ==========================================

class InvestigatorState(TypedDict):

    user_input: str
    selected_agent: str
    reasoning: str
    task: str
    specialist_result: str
    final_report: str

    image_base64: str | None
    image_mime_type: str | None


# ==========================================
# 10. MANAGER NODE
# ==========================================

def manager_node(state: InvestigatorState):

    print("\n--- MANAGER AGENT ---")

    has_image = bool(state["image_base64"])

    decision = manager_chain.invoke({
        "user_input": state["user_input"],
        "has_image": has_image
    })

    print("Selected Agent:", decision.agent)
    print("Reasoning:", decision.reasoning)
    print("Assigned Task:", decision.task)

    return {
        "selected_agent": decision.agent,
        "reasoning": decision.reasoning,
        "task": decision.task
    }


# ==========================================
# 11. CLAIM VERIFICATION NODE
# ==========================================

def claim_verification_node(state: InvestigatorState):

    print("\n--- CLAIM VERIFICATION AGENT ---")

    response = claim_verification_chain.invoke({
        "task": state["task"]
    })

    return {
        "specialist_result": response.content
    }


# ==========================================
# 12. SOURCE CREDIBILITY NODE
# ==========================================

def source_credibility_node(state: InvestigatorState):

    print("\n--- SOURCE CREDIBILITY AGENT ---")

    response = source_credibility_chain.invoke({
        "task": state["task"]
    })

    return {
        "specialist_result": response.content
    }


# ==========================================
# 13. IMAGE VERIFICATION NODE
# ==========================================

def image_verification_node(state: InvestigatorState):

    print("\n--- IMAGE VERIFICATION AGENT ---")

    image_base64 = state["image_base64"]

    # If no actual image is uploaded
    if not image_base64:

        response = image_text_chain.invoke({
            "task": state["task"]
        })

    else:

        mime_type = state["image_mime_type"]

        image_data_url = (
            f"data:{mime_type};base64,{image_base64}"
        )

        messages = [
            SystemMessage(content=IMAGE_SYSTEM_PROMPT),

            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            "Investigate the following image.\n\n"
                            + state["task"]
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url
                        }
                    }
                ]
            )
        ]

        # Send actual image to vision model
        response = vision_llm.invoke(messages)

    return {
        "specialist_result": response.content
    }


# ==========================================
# 14. FINAL MANAGER NODE
# ==========================================

def final_manager_node(state: InvestigatorState):

    print("\n--- FINAL MANAGER ---")

    if state["selected_agent"] == "unsupported":

        specialist_result = (
            "This request is outside the capabilities "
            "of the available specialist agents."
        )

    else:

        specialist_result = state["specialist_result"]

    response = final_manager_chain.invoke({
        "user_input": state["user_input"],
        "selected_agent": state["selected_agent"],
        "specialist_result": specialist_result
    })

    return {
        "final_report": response.content
    }


# ==========================================
# 15. CONDITIONAL ROUTING
# ==========================================

def route_to_specialist(state: InvestigatorState):

    selected_agent = state["selected_agent"]

    if selected_agent == "claim_verification":
        return "claim_verification"

    elif selected_agent == "source_credibility":
        return "source_credibility"

    elif selected_agent == "image_verification":
        return "image_verification"

    else:
        return "final_manager"


# ==========================================
# 16. BUILD LANGGRAPH
# ==========================================

workflow = StateGraph(InvestigatorState)

workflow.add_node("manager", manager_node)

workflow.add_node(
    "claim_verification",
    claim_verification_node
)

workflow.add_node(
    "source_credibility",
    source_credibility_node
)

workflow.add_node(
    "image_verification",
    image_verification_node
)

workflow.add_node(
    "final_manager",
    final_manager_node
)


# Starting edge
workflow.add_edge(START, "manager")


# Conditional routing
workflow.add_conditional_edges(
    "manager",
    route_to_specialist,
    {
        "claim_verification": "claim_verification",
        "source_credibility": "source_credibility",
        "image_verification": "image_verification",
        "final_manager": "final_manager"
    }
)


# Specialist to Final Manager
workflow.add_edge("claim_verification", "final_manager")
workflow.add_edge("source_credibility", "final_manager")
workflow.add_edge("image_verification", "final_manager")


# End
workflow.add_edge("final_manager", END)


# Compile
app = workflow.compile()


# ==========================================
# 17. RUN INVESTIGATION
# ==========================================

def run_investigation(
    user_input: str,
    image_bytes: bytes | None = None,
    image_mime_type: str | None = None
):

    image_base64 = None

    if image_bytes:

        if image_mime_type not in [
            "image/jpeg",
            "image/png",
            "image/webp"
        ]:
            raise ValueError(
                "Only JPG, JPEG, PNG and WEBP images are supported."
            )

        if len(image_bytes) > 15 * 1024 * 1024:
            raise ValueError(
                "Image must be smaller than 15 MB."
            )

        image_base64 = base64.b64encode(
            image_bytes
        ).decode("utf-8")

    initial_state = {
        "user_input": user_input,
        "selected_agent": "",
        "reasoning": "",
        "task": "",
        "specialist_result": "",
        "final_report": "",
        "image_base64": image_base64,
        "image_mime_type": image_mime_type
    }

    result = app.invoke(
    initial_state,
    config={
        "run_name": "AI Fake News Investigation",
        "tags": [
            "fake-news-investigator",
            "multi-agent",
            "langgraph"
        ],
        "metadata": {
            "application": "AI Fake News Investigator",
            "interface": "Streamlit"
        }
    }
)

    return result["final_report"]


# ==========================================
# 18. TERMINAL EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\n====================================")
    print("      AI FAKE NEWS INVESTIGATOR")
    print("====================================")

    print("\nUse Streamlit to upload actual images.")
    print("Type 'exit' to stop.")

    while True:

        user_input = input(
            "\nEnter your investigation request: "
        ).strip()

        if user_input.lower() in ["exit", "quit"]:
            print("Thank you for using the investigator!")
            break

        if not user_input:
            print("Please enter a valid request.")
            continue

        try:

            result = run_investigation(user_input)

            print("\n--- FINAL INVESTIGATION REPORT ---\n")
            print(result)

        except Exception as error:

            print("\nInvestigation failed:", error)
