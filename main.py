from ollama import ChatResponse, chat


def add(a: int, b: int) -> int:
    """
    Use this function to add two numbers.
    """
    return a + b


tools = [
    add,
]

messages = [
    {"role": "user", "content": "What is 123 plus 456?"},
]

response: ChatResponse = chat(
    "mistral",
    messages=messages,
    tools=tools,
)

print("--- Response text: ---")
print(response.message.content)
print("--- Response Tool call: ---")
print(response.message.tool_calls)

# check if AI returned a tool call
if not response.message.tool_calls:
    print("AI did not call any tool :(")
    exit()

# run the tool locally
tool_call = response.message.tool_calls[0]

# check that the model called the expected tool
if tool_call.function.name != "add":
    print(f"Unexpected tool: {tool_call.function.name}")
    exit()

result = add(**tool_call.function.arguments)
print("--- Tool result: ---")
print(result)

# send the result back to AI
messages.append(response.message)
messages.append({
    "role": "tool",
    "name": tool_call.function.name,
    "content": str(result),
})

# second call to get the final answer
response2: ChatResponse = chat(
    "mistral",
    messages=messages,
    tools=tools,
)

print("--- Final answer: ---")
print(response2.message.content)
