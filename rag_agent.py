import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os

if not os.path.exists("faiss_index"):
    raise FileNotFoundError("FAISS index not found. Run ingest.py first.")

if not os.path.exists("chunks.pkl"):
    raise FileNotFoundError("Chunks file not found. Run ingest.py first.")

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GEN_MODEL = "google/flan-t5-base"

embedder = SentenceTransformer(EMBED_MODEL)

index = faiss.read_index("faiss_index")

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)
with open("chunk_sources.pkl", "rb") as f:
    chunk_sources = pickle.load(f)

tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)

def retrieve(query, k=3):
    """Return top-k most similar chunks with scores"""
    query_emb = embedder.encode([query])
    query_emb = np.array(query_emb)

    faiss.normalize_L2(query_emb)

    distances, indices = index.search(query_emb, k)

    results = []
    for score, i in zip(distances[0], indices[0]):
        results.append({
            "chunk": chunks[i],
            "source": chunk_sources[i],
            "score": float(score)
        })

    return results

def generate_answer(query):
    top_chunks = retrieve(query)
    context_text = "\n\n".join([c["chunk"] for c in top_chunks])


    prompt = f"""
შენ ხარ ინფორმაციული ასისტენტი.

უპასუხე ქართულად მხოლოდ მოცემულ კონტექსტზე დაყრდნობით.
თუ პასუხი კონტექსტში არ მოიძებნება, დაწერე:
"მოცემულ დოკუმენტებში პასუხი ვერ მოიძებნა."

კონტექსტი:
{context_text}

კითხვა:
{query}
"""

    inputs = tokenizer(prompt,return_tensors="pt",truncation=True,max_length=1024)
    outputs = model.generate(**inputs, max_length=512)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer
