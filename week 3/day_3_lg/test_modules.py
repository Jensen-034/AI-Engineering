
import uuid
import pytest

import app

from langgraph.types import Command


# ==========================================
# MOCK LLM
# ==========================================

class FakeResponse:

    def __init__(self, content):
        self.content = content


class FakeLLM:

    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)

        return FakeResponse(next(self.responses))


# ==========================================
# TEST GENERATION NODE
# ==========================================

def test_generate_content(monkeypatch):

    fake_llm = FakeLLM([
        "Generated AI content"
    ])

    monkeypatch.setattr(app, "llm", fake_llm)

    state = {
        "user_input": "Write about AI",
        "generated_content": "",
        "evaluation": "",
        "approval_status": "",
        "human_feedback": "",
        "final_output": ""
    }

    result = app.generate_content(state)

    assert result["generated_content"] == "Generated AI content"


# ==========================================
# TEST EVALUATION NODE
# ==========================================

def test_evaluate_content(monkeypatch):

    fake_llm = FakeLLM([
        "Content is clear and relevant"
    ])

    monkeypatch.setattr(app, "llm", fake_llm)

    state = {
        "user_input": "Write about AI",
        "generated_content": "AI is transforming industries.",
        "evaluation": "",
        "approval_status": "",
        "human_feedback": "",
        "final_output": ""
    }

    result = app.evaluate_content(state)

    assert result["evaluation"] == "Content is clear and relevant"


# ==========================================
# TEST APPROVAL ROUTER
# ==========================================

def test_approval_router():

    approved_state = {
        "approval_status": "approved"
    }

    rejected_state = {
        "approval_status": "rejected"
    }

    assert app.approval_router(approved_state) == "approved"

    assert app.approval_router(rejected_state) == "rejected"


# ==========================================
# TEST HUMAN APPROVAL AND RESUME
# ==========================================

def test_human_approval_flow(monkeypatch):

    fake_llm = FakeLLM([
        "First generated content",
        "First evaluation"
    ])

    monkeypatch.setattr(app, "llm", fake_llm)

    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }

    initial_state = {
        "user_input": "Write about AI Agents",
        "generated_content": "",
        "evaluation": "",
        "approval_status": "",
        "human_feedback": "",
        "final_output": ""
    }

    result = app.graph.invoke(initial_state, config=config)

    # Verify interruption

    assert "__interrupt__" in result

    # Resume with human approval

    result = app.graph.invoke(
        Command(
            resume={
                "decision": "approved",
                "feedback": ""
            }
        ),
        config=config
    )

    assert result["approval_status"] == "approved"

    assert result["final_output"] == "First generated content"


# ==========================================
# TEST REJECTION AND REGENERATION
# ==========================================

def test_rejection_and_regeneration(monkeypatch):

    fake_llm = FakeLLM([
        "First generated content",
        "First evaluation",
        "Revised generated content",
        "Revised evaluation"
    ])

    monkeypatch.setattr(app, "llm", fake_llm)

    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }

    initial_state = {
        "user_input": "Write about AI Agents",
        "generated_content": "",
        "evaluation": "",
        "approval_status": "",
        "human_feedback": "",
        "final_output": ""
    }

    # First execution

    result = app.graph.invoke(initial_state, config=config)

    assert "__interrupt__" in result

    # Reject the first content

    result = app.graph.invoke(
        Command(
            resume={
                "decision": "rejected",
                "feedback": "Make it more professional."
            }
        ),
        config=config
    )

    # Graph should interrupt again for review

    assert "__interrupt__" in result

    # Verify regenerated content

    interrupt_data = result["__interrupt__"][0].value

    assert interrupt_data["generated_content"] == "Revised generated content"

    # Approve revised content

    result = app.graph.invoke(
        Command(
            resume={
                "decision": "approved",
                "feedback": ""
            }
        ),
        config=config
    )

    assert result["final_output"] == "Revised generated content"
