
import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 1. Define the functions our AI can use

def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return "Error: Cannot divide by zero"
    return a / b


# 2. Tell the AI which tools are available

tools = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "subtract",
            "description": "Subtract the second number from the first",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "divide",
            "description": "Divide the first number by the second",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    }
]

# 3. Map tool names to actual Python functions

available_functions = {
    "add": add,
    "subtract": subtract,
    "multiply": multiply,
    "divide": divide
}


# 4. Ask the AI to process the user's request

user_input = input("You: ")

messages = [
    {
        "role": "system",
        "content": (
            "You are a calculator assistant. "
            "Use the provided tools for arithmetic calculations. "
            "Never invent tool results."
        )
    },
    {
        "role": "user",
        "content": user_input
    }
]

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

assistant_message = response.choices[0].message
messages.append(assistant_message)

# 5. Execute the function requested by the AI

if assistant_message.tool_calls:
    for tool_call in assistant_message.tool_calls:
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        if function_name not in available_functions:
            result = "Error: Unknown function"
        else:
            try:
                if set(arguments) != {"a", "b"}:
                    raise ValueError("Invalid arguments")

                a = arguments["a"]
                b = arguments["b"]

                if (
                    isinstance(a, bool) or not isinstance(a, (int, float))
                    or isinstance(b, bool) or not isinstance(b, (int, float))
                ):
                    raise ValueError("Arguments must be numbers")

                result = available_functions[function_name](a, b)

            except (ValueError, TypeError, KeyError):
                result = "Error: Invalid function arguments"

        print(f"\nTool called: {function_name}")
        print(f"Tool result: {result}")

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": str(result)
        })

    # 6. Send the result back to the AI for its final answer

    final_response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        tools=tools,
        tool_choice="none"
    )

    print("\nAI:", final_response.choices[0].message.content)

else:
    print("\nAI:", assistant_message.content)
