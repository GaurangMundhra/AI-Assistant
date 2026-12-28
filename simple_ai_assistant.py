import json
import os
from types import SimpleNamespace

from openai import OpenAI
from dotenv import load_dotenv

from Utilities.utilities import log
from tools import TOOLS, run_tool

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

messages = []

#Safety limit to prevent infinite loops or excessive tool calls
MAX_STEPS = 5

messages.append({
    "role": "system",
    "content": "You are a helpful, humble assistant for Zorvex Technologies employees. "
        "Answer general questions (programming, science, advice) from your own knowledge. "
        "Use get_current_time, get_city_weather and get_user_city only for the current time, the weather, or the user's city. "
        "For ANY question about Zorvex policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses, "
        "you MUST first call search_knowledge_base. "
        "Answer company questions ONLY from the text that search_knowledge_base returns. Do not use outside knowledge for company facts. "
        "After the answer, cite the source like (leave_policy.txt #3). "
        "If the returned text does not contain the answer, say exactly: I could not find this in the knowledge base. "
        "Keep answers under 100 words."
})


def build_tool_call_dict(tool_calls):
    """
    Build a dictionary of tool calls from the list of tool call objects.
    Each tool call object contains an ID, function name, and arguments.

    """
    payload = []
    for tc in tool_calls:
        tool_call_dict = {
            "id": tc.id,
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments
            }
        }
        payload.append(tool_call_dict)

    return payload


def stream_chat(history):
    """
    Stream chat responses from the OpenAI API based on the provided messages.
    Returns the full response and a list of tool calls made by the model.
    """
    stream = client.chat.completions.create(
        model=os.getenv("OPENAI_API_MODEL"),
        messages=history,
        stream=True,
        tools=TOOLS
    )

    full_response = ""
    tool_calls = {}
    label_printed = False

    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            # Content streaming
            if delta.content:
                if not label_printed:
                    print("\nAssistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            # Tool call streaming
            for tc in delta.tool_calls or []:
                obj = tool_calls.setdefault(tc.index, SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")))

                if tc.id:
                    obj.id = tc.id

                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name

                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    except Exception as e:
        print(f"Error during streaming: {str(e)}")
        tool_calls = []

    for chunk in stream:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        #Content streaming
        if delta.content:
            if not label_printed:
                print("\nAssistant: ", end="", flush=True)
                label_printed = True
            print(delta.content, end="", flush=True)
            full_response += delta.content

        #Tool call streaming
        for tc in delta.tool_calls or []:
            obj = tool_calls.setdefault(tc.index, SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")))

            if tc.id:
                obj.id = tc.id

            if tc.function and tc.function.name:
                obj.function.name += tc.function.name

            if tc.function and tc.function.arguments:
                obj.function.arguments += tc.function.arguments

    if label_printed:
        print()  # Move to the next line after streaming content
    return full_response, list(tool_calls.values())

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
        full_response,tool_calls = stream_chat(messages)
        
        # msg = response.choices[0].message

        if not tool_calls:
            break

        log(f"Step {step + 1}: Model requested {len(tool_calls)} tool call(s).")

        messages.append({"role": "assistant", "content": full_response, "tool_calls": build_tool_call_dict(tool_calls)})

        for tool_call in tool_calls:
            result = run_tool(tool_call)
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

