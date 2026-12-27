import os
from urllib import response

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

EMBED_MODEL = os.getenv("OPENAI_EMBEDDINGS_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

#Load the documents from the knowledge base folder
def load_documents(folder_path):
    """
    Load all text documents from the specified folder and return a list of their contents.
    
    Args:
        folder_path (str): Path to the folder containing text documents.
    """
    documents = []
    for filename in sorted(os.listdir(folder_path)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder_path, filename)
        with open(path, 'r', encoding='utf-8') as file:
            documents.append({
                "source": filename,
                "text": file.read()
            })
    return documents

#Get embedding for a given text using the specified embedding model
def get_embedding(text):
    """
    Get the embedding vector for the given text using the specified embedding model.
    
    Args:
        text (str): The input text to generate an embedding for.
    """
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding

#cosine similarity between two vectors
def cosine_similarity(vec1, vec2):
    """
    Calculate the cosine similarity between two vectors.
    
    Args:
        vec1 (list): First vector.
        vec2 (list): Second vector.
    """
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2) if norm_vec1 and norm_vec2 else 0.0

#Add embeddings in the documents
def add_embeddings(documents):

    """
    Add embeddings to each document using the specified embedding model.
    
    Args:
        documents (list): List of documents, each represented as a dictionary with 'source' and 'text'.
    """
    for doc in documents:
        vector = get_embedding(doc["text"])
        doc["embedding"] = vector

    return documents

#Search for the most relevant documents based on the query
def search_documents(query, documents, top_k=3):
    query_vector = get_embedding(query)
    
    results = []
    for doc in documents:
        similarity = cosine_similarity(query_vector, doc["embedding"])
        results.append({
            "score": float(similarity),
            "source": doc["source"],
            "text": doc["text"],
            "size": len(doc["text"]),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

#test the document search functionality
def test(user_query,documents,top_k=3):
    """
    Test the document search functionality by searching for the most relevant documents based on the user query.
    
    Args:
        user_query (str): The user's query to search for relevant documents.
        documents (list): List of documents with embeddings.
    """
    results = search_documents(user_query, documents, top_k=top_k)
    print(f"Top {len(results)} results for query: '{user_query}'")
    for idx, result in enumerate(results):
        print(f"\nResult {idx + 1}:")
        print(f"Source: {result['source']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Size: {result['size']} characters")
        print(f"Text: {result['text'][:200]}...")  # Print first 200 characters of the text

#Let's start testing the document search functionality
documents = load_documents(KB_FOLDER)
documents_with_embeddings = add_embeddings(documents)

print(f"We have loaded and embedded {len(documents_with_embeddings)} documents from the knowledge base folder: '{KB_FOLDER}'.")

user_query = "How many days I will get maternity leave FOR?"

test(user_query, documents_with_embeddings, top_k=3)
