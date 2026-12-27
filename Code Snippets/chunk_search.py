import os
from urllib import response

from annotated_types import doc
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
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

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
def add_embeddings(chunks):
    #Add embeddings to each chunk in the list of chunks
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["embedding"] = vector

    return chunks

#Search for the most relevant documents based on the query
def search_documents(query, chunks, top_k=3):
    query_vector = get_embedding(query)
    
    results = []
    for chunk in chunks:
        similarity = cosine_similarity(query_vector, chunk["embedding"])
        results.append({
            "score": float(similarity),
            "source": chunk["source"],
            "chunk_id": chunk.get("chunk_id", None),
            "text": chunk["text"],
            "size": len(chunk["text"]),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def save_vector_store(chunks, vector_store_file):
    """
    Save chunks and embeddings to a JSON file.
    Create parent directories if they don't exist.
    """
    import json

    # Create parent directory
    directory = os.path.dirname(vector_store_file)

    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(vector_store_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=4)


def load_vector_store(input_file=VECTOR_STORE_FILE):
    """
    Load the vector store (chunks with embeddings) from a JSON file.
    
    Args:
        input_file (str): Path to the input JSON file.
    """
    import json
    with open(input_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    return chunks

def chunk_document(document, chunk_size=500):
    chunks = []

    for part in document["text"].split("\n\n"):
        part = part.strip()
        if not part:
            continue

        for i in range(0, len(part), chunk_size):
            chunk_text = part[i:i + chunk_size].strip()
            if chunk_text:
                chunks.append({
                    "source": document["source"],
                    "chunk_id": f"{document['source']}_chunk_{len(chunks) + 1}",
                    "text": chunk_text
                })
    return chunks
 
def create_chunks():
    """
    Create chunks of text from documents in the specified folder.
    
    Args:
        folder_path (str): Path to the folder containing text documents.
        chunk_size (int): Maximum size of each chunk in characters.
    """
    documents = load_documents(KB_FOLDER)
    chunks = []
    for doc in documents:
        chunks.extend(chunk_document(doc))
    return chunks


#test the document search functionality
def test(user_query,chunks,top_k=3):
    """
    Test the document search functionality by searching for the most relevant documents based on the user query.
    
    Args:
        user_query (str): The user's query to search for relevant documents.
        chunks (list): List of chunks with embeddings.
    """
    results = search_documents(user_query, chunks, top_k=top_k)
    print(f"Top {len(results)} results for query: '{user_query}'")
    for idx, result in enumerate(results):
        print(f"\nResult {idx + 1}:")
        print(f"Source: {result['source']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Size: {result['size']} characters")
        print(f"Text: {result['text'][:200]}...")  # Print first 200 characters of the text

if os.path.exists(VECTOR_STORE_FILE):
    print(f"Loading vector store from '{VECTOR_STORE_FILE}'...")
    chunks_with_embeddings = load_vector_store(VECTOR_STORE_FILE)
else:
    print(f"Creating chunks and embeddings from documents in '{KB_FOLDER}'...")
    chunks = create_chunks()
    chunks_with_embeddings = add_embeddings(chunks)
    save_vector_store(chunks_with_embeddings, VECTOR_STORE_FILE)
    print(f"Vector store saved to '{VECTOR_STORE_FILE}'.")

print(f"We have loaded and embedded {len(chunks_with_embeddings)} chunks from the knowledge base folder: '{KB_FOLDER}'.")

user_query = "What are the benefits of maternity leave?"

test(user_query, chunks_with_embeddings, top_k=3)
