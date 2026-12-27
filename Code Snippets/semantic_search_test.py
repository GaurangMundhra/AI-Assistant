import os
from dotenv import load_dotenv
import numpy as np

from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),  
    api_key=os.getenv("OPENAI_API_KEY"),
)

def get_embeddings(texts):
    """
    Get embeddings for a list of texts using the OpenAI API.
    
    Args:
        texts (list): A list of strings to get embeddings for.
    """
    response = client.embeddings.create(
        model=os.getenv("OPENAI_EMBEDDINGS_MODEL"), 
        input=texts
    )
    return [item.embedding for item in response.data]

def cosine_similarity(vec_a, vec_b):
    """
    Calculate the cosine similarity between two vectors.
    
    Args:
        vec_a (list): First vector.
        vec_b (list): Second vector.
        
    Returns:
        float: Cosine similarity between vec_a and vec_b.
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)  
    return dot_product / (norm_a * norm_b) if norm_a and norm_b else 0.0


text1 = "Hello, world!"
text2 = "This is a test of the embeddings API."
text3 = "Goodbye, world!"

embedding1 = get_embeddings([text1])[0]
embedding2 = get_embeddings([text2])[0]
embedding3 = get_embeddings([text3])[0]

similarity_1_2 = cosine_similarity(embedding1, embedding2)
similarity_1_3 = cosine_similarity(embedding1, embedding3)
similarity_2_3 = cosine_similarity(embedding2, embedding3)

# Print the cosine similarity results
print(f"Cosine similarity between text1 and text2: {similarity_1_2:.4f}")
print(f"Cosine similarity between text1 and text3: {similarity_1_3:.4f}")
print(f"Cosine similarity between text2 and text3: {similarity_2_3:.4f}")