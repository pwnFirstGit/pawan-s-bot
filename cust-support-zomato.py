import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import requests


# ============================================================
# 1. LOAD KNOWLEDGE BASE
# ============================================================

def load_documents(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    # Each "---" represents one document/chunk
    documents = [
        doc.strip()
        for doc in text.split("---")
        if doc.strip()
    ]

    return documents


# ============================================================
# 2. CREATE EMBEDDINGS
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

documents = load_documents("zomato_support.txt")

document_embeddings = embedding_model.encode(
    documents,
    convert_to_numpy=True
)

# Normalize embeddings for cosine similarity
document_embeddings = document_embeddings.astype("float32")

faiss.normalize_L2(document_embeddings)


# ============================================================
# 3. CREATE VECTOR DATABASE
# ============================================================

dimension = document_embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(document_embeddings)


# ============================================================
# 4. RETRIEVE RELEVANT DOCUMENTS
# ============================================================

def retrieve_documents(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": documents[idx],
            "score": float(score)
        })

    return results


# ============================================================
# 5. GENERATE ANSWER USING LLM
# ============================================================

def generate_answer(query, retrieved_documents):

    context = "\n\n".join(
        doc["text"]
        for doc in retrieved_documents
    )

    prompt = f"""
You are a customer-support chatbot for a food-delivery
platform similar to Zomato.

Answer the customer's question using ONLY the provided
support information.

If the information is not available in the context,
say that you do not have enough information.

Do not invent policies, refunds, prices, delivery times,
or other information.

CONTEXT:
{context}

CUSTOMER QUESTION:
{query}

ANSWER:
"""

    #Ollama running locally
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        }
    )

    response.raise_for_status()

    return response.json()["response"]


# ============================================================
# 6. COMPLETE RAG PIPELINE
# ============================================================

def rag(query):

    # Retrieval
    retrieved_documents = retrieve_documents(
        query,
        top_k=3
    )

    # Generation
    answer = generate_answer(
        query,
        retrieved_documents
    )

    return answer, retrieved_documents


# ============================================================
# 7. CHATBOT
# ============================================================

if __name__ == "__main__":

    print("Zomato Customer Support Chatbot")
    print("Type 'exit' to stop.\n")

    while True:

        query = input("Customer: ")

        if query.lower() == "exit":
            break

        answer, documents = rag(query)

        print("\nBot:", answer)

        print("\nRetrieved Context:")

        for i, doc in enumerate(documents, 1):

            print(
                f"\n[{i}] Similarity: "
                f"{doc['score']:.3f}"
            )

            print(doc["text"])

        print("\n" + "=" * 60)