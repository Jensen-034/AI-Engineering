
import os
import ast
import json
import operator
import requests

from dotenv import load_dotenv
from groq import Groq

# --------------------------------
# CONFIGURATION
# --------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from your .env file")

client = Groq(api_key=api_key)

# Change this if the model is unavailable in your Groq account.
MODEL = "openai/gpt-oss-20b"


def ask_groq(system_prompt, user_prompt, temperature=0):
    """Send a request to the Groq chat completion API."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=temperature
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("Groq returned an empty response")

    return content.strip()


def parse_json_response(content):
    """Parse JSON, including JSON surrounded by Markdown fences."""
    content = content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0].strip()

    return json.loads(content)


# --------------------------------
# AGENT 1: COORDINATOR
# --------------------------------

def coordinator_agent(question):
    print("\n[Coordinator Agent] Analyzing the task...")

    prompt = """
You are the coordinator of a multi-agent AI system.

Available agents:
- research: Find information using web search.
- calculator: Perform mathematical calculations.
- coding: Write, debug, or explain programming code.

Choose one or more agents based on the user's request.
For simple general questions, choose no agents.

Return ONLY valid JSON in this format:
{
  "agents": ["research"],
  "reason": "Brief explanation"
}

Rules:
- Calculations: calculator.
- Current information or research: research.
- Programming questions: coding.
- Tasks needing multiple capabilities: select multiple agents.
- General conceptual questions: no agents if specialists are unnecessary.
"""

    content = ask_groq(prompt, question)
    decision = parse_json_response(content)

    allowed = {"research", "calculator", "coding"}
    selected = decision.get("agents", [])

    if not isinstance(selected, list):
        raise ValueError("Invalid agent selection")

    if not all(isinstance(name, str) and name in allowed
               for name in selected):
        raise ValueError("Coordinator selected an unknown agent")

    selected = list(dict.fromkeys(selected))

    print("Selected agents:", selected or ["none"])
    print("Reason:", decision.get("reason", "Not provided"))

    return selected


# --------------------------------
# AGENT 2: RESEARCH AGENT
# --------------------------------

def research_agent(question):
    print("\n[Research Agent] Searching for information...")

    try:
        response = requests.get(
            "https://api.duckduckgo.com/",
            params={
                "q": question,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1
            },
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        results = []

        if data.get("AbstractText"):
            results.append(
                "Summary: " + data["AbstractText"]
            )

        for item in data.get("RelatedTopics", []):
            if isinstance(item, dict) and item.get("Text"):
                results.append(item["Text"])

            # Some DuckDuckGo results group topics under Topics.
            elif isinstance(item, dict) and isinstance(
                item.get("Topics"), list
            ):
                for subitem in item["Topics"]:
                    if isinstance(subitem, dict) and subitem.get("Text"):
                        results.append(subitem["Text"])

        if not results:
            return (
                "The DuckDuckGo Instant Answer API returned no useful "
                "results. This is not a comprehensive web search."
            )

        return "\n".join(results[:5])

    except Exception as error:
        return "Research failed: {}".format(error)


# --------------------------------
# AGENT 3: CALCULATOR AGENT
# --------------------------------

def calculator_agent(question):
    print("\n[Calculator Agent] Performing calculation...")

    prompt = """
Extract the mathematical expression requested by the user.

Return ONLY JSON:
{"expression": "25 + 15"}

Use only numeric arithmetic expressions.
If no clear expression exists, return:
{"expression": ""}
"""

    content = ask_groq(prompt, question)
    expression = parse_json_response(content).get("expression", "")

    if not isinstance(expression, str) or not expression.strip():
        return "No mathematical expression could be extracted."

    # Supported arithmetic operators.
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos
    }

    def evaluate(node):
        # Python 3.8 uses ast.Num for numeric literals.
        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return node.value
            raise ValueError("Only numeric values are allowed")

        if isinstance(node, ast.Num):
            if type(node.n) in (int, float):
                return node.n
            raise ValueError("Only numeric values are allowed")

        if isinstance(node, ast.UnaryOp):
            op = type(node.op)

            if op not in allowed_ops:
                raise ValueError("Unsupported operator")

            return allowed_ops[op](evaluate(node.operand))

        if isinstance(node, ast.BinOp):
            op = type(node.op)

            if op not in allowed_ops:
                raise ValueError("Unsupported operator")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if op in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                raise ValueError("Division by zero")

            if op == ast.Pow:
                if abs(right) > 10 or abs(left) > 1000000:
                    raise ValueError("Exponentiation limit exceeded")

            result = allowed_ops[op](left, right)

            if isinstance(result, (int, float)):
                if abs(result) > 1e100:
                    raise ValueError("Result is too large")

            return result

        raise ValueError("Invalid mathematical expression")

    try:
        # Limit expression length to reduce abuse.
        if len(expression) > 200:
            raise ValueError("Expression is too long")

        tree = ast.parse(expression, mode="eval")
        result = evaluate(tree.body)

        print("Calculation: {} = {}".format(expression, result))

        return "Expression: {}\nResult: {}".format(expression, result)

    except Exception as error:
        return "Calculation failed: {}".format(error)


# --------------------------------
# AGENT 4: CODING AGENT
# --------------------------------

def coding_agent(question):
    print("\n[Coding Agent] Working on the programming task...")

    prompt = """
You are a Python programming specialist.

- Write correct, readable code.
- Explain important parts simply.
- For debugging, identify the cause and provide a fix.
- Do not claim that code was executed or tested unless it was.
"""

    return ask_groq(prompt, question, temperature=0.2)


# --------------------------------
# AGENT 5: REVIEWER AGENT
# --------------------------------

def reviewer_agent(question, results):
    print("\n[Reviewer Agent] Reviewing and combining results...")

    prompt = """
You are the final reviewer in a multi-agent system.

Answer the user's original question using the provided agent outputs.

Rules:
- Check arithmetic against the calculator output.
- Distinguish search results from verified facts.
- If an agent failed or returned no results, disclose that limitation.
- Never invent evidence or claim that code was executed.
- If no specialist was needed, answer using your general knowledge.
- Give a clear, helpful final answer.
"""

    user_prompt = (
        "Original question:\n{}\n\nAgent results:\n{}".format(
            question,
            json.dumps(results, indent=2)
        )
    )

    return ask_groq(prompt, user_prompt, temperature=0.2)


# --------------------------------
# MAIN MULTI-AGENT WORKFLOW
# --------------------------------

def run_multi_agent(question):
    selected_agents = coordinator_agent(question)

    results = {}

    agent_functions = {
        "research": research_agent,
        "calculator": calculator_agent,
        "coding": coding_agent
    }

    for agent_name in selected_agents:
        try:
            results[agent_name] = agent_functions[agent_name](question)
        except Exception as error:
            results[agent_name] = "Agent error: {}".format(error)

    if not results:
        results["general"] = (
            "No specialist agent was required. "
            "Answer using general knowledge."
        )

    return reviewer_agent(question, results)


# --------------------------------
# CHAT LOOP
# --------------------------------

if __name__ == "__main__":
    print("=== Multi-Agent AI System ===")
    print("Agents: Coordinator, Research, Calculator, Coding, Reviewer")
    print("LLM provider: Groq")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "exit":
            print("System: Goodbye!")
            break

        if not question:
            continue

        try:
            answer = run_multi_agent(question)
            print("\nFinal Answer:\n{}\n".format(answer))

        except Exception as error:
            print("\nSystem error: {}\n".format(error))
