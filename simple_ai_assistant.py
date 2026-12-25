import json

from openai import OpenAI
from dotenv import load_dotenv
import os

from tools import TOOLS,FUNCTION_NAME_TO_FUNCTION_MAP

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

messages = []

#Safety limit to prevent infinite loops or excessive tool calls
MAX_STEPS = 5

messages.append({"role": "system", "content": "You are a helpful assistant and answer within 20 words."})

#Chat Loop
while True:
    user_input = input("\nGaurang: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the assistant. Goodbye!")
        break

    messages.append({"role": "user", "content": user_input})

    # Case 1: Model wants to invoke a tool
    # Chained Tool Calls: The model can call multiple tools in a single response, and the assistant will execute them in order.
    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
                model=os.getenv("OPENAI_API_MODEL"),
                messages=messages,
                tools=TOOLS,
            )
        
        msg = response.choices[0].message

        if not msg.tool_calls:
            break

        messages.append(msg)

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = {}

            try:
                func_args = json.loads(tool_call.function.arguments)
                fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(func_name)
                result = fn(**func_args)
            except Exception as e:
                result = f"Error executing function {func_name}: {str(e)}" 

            messages.append({
                "role": "tool",
                "content": str(result),
                "tool_call_id": tool_call.id,
            })

    else:
        fallback_msg = "Maximum tool calls reached. Please refine your query."
        messages.append({
            "role": "assistant",
            "content": fallback_msg
        })
        print(f"\nAssistant: {fallback_msg}")
        continue

    # Case 2: Normal response or final response after tool execution
    messages.append({
        "role": "assistant",
        "content": msg.content or "",
    })

    print(f"\nAssistant: {msg.content}")
