from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define shared state
class WorkflowState(TypedDict):
    user_input: str
    analysis: str
    response: str


# 2. Define nodes

def input_node(state: WorkflowState):
    print("Executing Input Node...")

    return {
        "user_input": state["user_input"]
    }


def analysis_node(state: WorkflowState):
    print("Executing Analysis Node...")

    user_text = state["user_input"]

    analysis = f"The input contains {len(user_text.split())} words."

    return {
        "analysis": analysis
    }


def response_node(state: WorkflowState):
    print("Executing Response Node...")

    response = (
        f"Your input: {state['user_input']}\n"
        f"Analysis: {state['analysis']}\n"
        "Processing completed successfully!"
    )

    return {
        "response": response
    }


# 3. Create graph builder
builder = StateGraph(WorkflowState)


# 4. Register nodes
builder.add_node("input_node", input_node)
builder.add_node("analysis_node", analysis_node)
builder.add_node("response_node", response_node)


# 5. Connect nodes using edges
builder.add_edge(START, "input_node")
builder.add_edge("input_node", "analysis_node")
builder.add_edge("analysis_node", "response_node")
builder.add_edge("response_node", END)


# 6. Compile graph
graph = builder.compile()


# 7. Execute graph
initial_state = {
    "user_input": "I am learning LangGraph and AI Engineering",
    "analysis": "",
    "response": ""
}

result = graph.invoke(initial_state)


# 8. Display output
print("\nFinal Output:")
print(result["response"])