import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

stream = client.chat.completions.create(
    model=os.getenv("OPENAI_API_MODEL"),
    messages=[
        {"role": "user", "content": "Explain the theory of relativity in simple terms."}
    ],
    stream=True
)

full_response = ""

for chunk in stream:
    if not chunk.choices:
        continue
    
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
        full_response += chunk.choices[0].delta.content

print("\n\nFull response received:")
print(full_response)