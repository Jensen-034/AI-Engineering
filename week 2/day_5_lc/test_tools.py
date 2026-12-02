from tools.calculator import add, subtract, multiply, divide

tools = [add, subtract, multiply, divide]

for item in tools:
    print("Tool:", item.name)
    print("Description:", item.description)
    print("Schema:", item.args_schema.model_json_schema())
    print("-" * 40)

result = multiply.invoke({"a": 25, "b": 16})
print("Multiplication result:", result)
