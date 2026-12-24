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

messages.append({"role": "system", "content": "You are a helpful assistant and answer within 20 words."})


while True:
    user_input = input("\nGaurang: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the assistant. Goodbye!")
        break

    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_API_MODEL"),
        messages=messages,
        tools=TOOLS,
    )

    msg = response.choices[0].message

    # Case 1: Model wants to invoke a tool
    if msg.tool_calls:
        messages.append(msg)

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(func_name)

            if fn is None:
                result = f"Error: Function {func_name} not found."
            else:
                result = fn(**func_args)

            messages.append({
                "role": "tool",
                "content": str(result),
                "tool_call_id": tool_call.id,
            })

        # Get the model's response after executing tools
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_API_MODEL"),
            messages=messages,
            tools=TOOLS,
        )

        msg = response.choices[0].message

    # Case 2: Normal response or final response after tool execution
    messages.append({
        "role": "assistant",
        "content": msg.content or "",
    })

    print(f"\nAssistant: {msg.content}")
