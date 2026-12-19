"""Answer questions about the annual report using retrieved chunks and Mistral."""
import os
import sys

import chromadb
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from src.ingest import COLLECTION, DB_PATH, EMBED_MODEL

load_dotenv()
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"
LLM_MODEL = "mistral-small-latest"

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def retrieve(question, k=5):
    """Return the k chunks closest in meaning to the question."""
    collection = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)
    query_vec = get_model().encode([question]).tolist()
    res = collection.query(query_embeddings=query_vec, n_results=k)
    return [
        {"text": doc, "page": meta["page"], "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def build_prompt(question, chunks):
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in chunks)
    return (
        "You answer questions about Hermès's 2025 annual report.\n"
        "Use ONLY the context below. Cite the pages you used, like (p. 12).\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )


def call_llm(prompt):
    resp = requests.post(
        MISTRAL_URL,
        headers={"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}"},
        json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def answer(question, k=5):
    chunks = retrieve(question, k)
    text = call_llm(build_prompt(question, chunks))
    return {"answer": text, "pages": sorted({c["page"] for c in chunks})}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What was Hermès's revenue in 2025?"
    result = answer(q)
    print(result["answer"])
    print("\nRetrieved pages:", result["pages"])