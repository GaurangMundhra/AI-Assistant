import os
from types import SimpleNamespace
from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

stream = client.chat.completions.create(
    model=os.getenv("OPENAI_API_MODEL"),
    messages=[
        {"role": "user", "content": "Tell me the current time and weather in Pune, India."}
    ],
    stream=True,
    tools=TOOLS
)

full_response = ""
calls = {}

for chunk in stream:
    if not chunk.choices:
        continue

    delta = chunk.choices[0].delta
    for tc in delta.tool_calls or []:
        obj = calls.setdefault(tc.id, SimpleNamespace(id = None, function = SimpleNamespace(name = "", arguments = "")))

        if tc.id:
            obj.id = tc.id

        if tc.function and tc.function.name:
            obj.function.name += tc.function.name

        if tc.function and tc.function.arguments:
            obj.function.arguments += tc.function.arguments


    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])
        
        

# print("\n\nFull response received:")
# print(full_response)