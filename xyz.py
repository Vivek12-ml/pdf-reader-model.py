# rag_pdf_faiss.py
import os
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def split_text(text, chunk_size=300):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks


def create_faiss_index(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings, dtype=np.float32))
    return index, model, embeddings


def retrieve_answer(query, model, index, chunks, top_k=3):
    query_vector = model.encode([query])
    distances, indices = index.search(np.array(query_vector, dtype=np.float32), top_k)

    results = [chunks[i] for i in indices[0]]
    return results


if __name__ == "__main__":
    pdf_path = "HIS.pdf" 
    print("Extracting text from PDF")
    text = extract_text_from_pdf(pdf_path)

    print("Splitting text.")
    chunks = split_text(text)

    print("Creating FAISS index.")
    index, model, embeddings = create_faiss_index(chunks)

    print("Ready! Ask questions about your PDF.\n")

    while True:
        query = input("Enter your question (or type 'exit' to quit): ")
        if query.lower() == "exit":
            break
        results = retrieve_answer(query, model, index, chunks)
        print("\nAnswer (Top Results):")
        for i, res in enumerate(results):
            print(f"\n[{i+1}] {res[:800]}...")
        print("\n" + "-"*100 + "\n")
