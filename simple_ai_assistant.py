from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

messages = []

messages.append({"role": "system", "content": "Act as an interviewer and respond under 20 words."})

while True:
    user_input = input("\nGaurang: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the assistant. Goodbye!")
        break

    messages.append({"role": "user", "content": user_input})
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_API_MODEL"),
        messages=messages,)

    messages.append({"role": "assistant", "content": response.choices[0].message.content})

    print("Assistant:" + response.choices[0].message.content)