import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_PATH = "data"
INDEX_PATH = "faiss_index"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_documents():
    """Load all text files from data/ folder"""
    documents = []
    filenames = []
    for file in os.listdir(DATA_PATH):
        if file.endswith(".txt"):
            with open(os.path.join(DATA_PATH, file), "r", encoding="utf-8") as f:
                documents.append(f.read())
                filenames.append(file)
    return documents, filenames


def chunk_text(text, chunk_size=500):
    """Split text into chunks of ~500 words"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks


if __name__ == "__main__":
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Loading documents...")
    docs, filenames = load_documents()

    print("Chunking documents...")
    all_chunks = []
    chunk_sources = []
    for doc, fname in zip(docs, filenames):
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)
        chunk_sources.extend([fname] * len(chunks))

    print(f"Total chunks: {len(all_chunks)}")

    print("Creating embeddings...")
    embeddings = model.encode(all_chunks, show_progress_bar=True)
    embeddings = np.array(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    print("Saving FAISS index and chunks...")
    faiss.write_index(index, INDEX_PATH)
    with open("chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)
    with open("chunk_sources.pkl", "wb") as f:
        pickle.dump(chunk_sources, f)

    print("Ingest finished! Index ready for retrieval.")
