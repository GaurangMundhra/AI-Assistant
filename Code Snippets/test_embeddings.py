
import os
from dotenv import load_dotenv

from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),  
    api_key=os.getenv("OPENAI_API_KEY"),
)

response = client.embeddings.create(
    model=os.getenv("OPENAI_EMBEDDINGS_MODEL"), 
    input=["Hello, world!", "This is a test of the embeddings API."]
)
print(len(response.data[0].embedding))  # Print the length of the first embedding vector
print(len(response.data[1].embedding))  # Print the length of the second embedding vector
