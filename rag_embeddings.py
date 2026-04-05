import os
import re
import requests
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pickle

CODE_EXTENSIONS = (".cpp", ".cc", ".cxx", ".h", ".hpp")
IGNORE_DIRS = {"build", "out", ".git", "cmake-build-debug", "cmake-build-release"}

EMBED_MODEL_NAME = "BAAI/bge-base-en-v1.5"

embed_model = SentenceTransformer(EMBED_MODEL_NAME)
def load_code_files(repo_path):
    chunks = []

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        for file in files:
            path = os.path.join(root, file)

            if file == "CMakeLists.txt" or file.endswith(CODE_EXTENSIONS):
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()

                    chunks.extend(chunk_cpp_code(content, path))

                except Exception as e:
                    print(f"Error reading {path}: {e}")

    return chunks
def chunk_cpp_code(code, file_path):
    chunks = []

    pattern = r"(class\s+\w+.*?\{.*?\};|[\w:<>\*&]+\s+\w+\s*\([^)]*\)\s*\{)"
    matches = list(re.finditer(pattern, code, re.DOTALL))

    if not matches:
        return fallback_chunk(code, file_path)

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(code)

        chunk_text = code[start:end].strip()

        if len(chunk_text) > 50:
            chunks.append({
                "content": chunk_text,
                "file": file_path
            })

    return chunks
def fallback_chunk(code, file_path):
    lines = code.split("\n")
    chunk_size = 80

    return [
        {"content": "\n".join(lines[i:i+chunk_size]), "file": file_path}
        for i in range(0, len(lines), chunk_size)
    ]
def build_index(chunks):
    texts = [c["content"] for c in chunks]

    print("Generating embeddings...")
    embeddings = embed_model.encode(texts, show_progress_bar=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    return index, embeddings
def search_chunks(query, chunks, index, top_k=3):
    query_embedding = embed_model.encode([query])

    distances, indices = index.search(np.array(query_embedding), top_k)

    return [chunks[i] for i in indices[0]]

def query_llm(context, question):
    prompt = f"""
You are a senior C++ engineer.

Answer the question using ONLY the provided context.
Be specific and reference file names when possible.

Context:
{context}

Question:
{question}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "deepseek-coder:6.7b",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]
def save_index(index, chunks, path="data"):
    os.makedirs(path, exist_ok=True)

    faiss.write_index(index, f"{path}/index.faiss")

    with open(f"{path}/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("Index saved to disk.")
def load_index(path="data"):
    try:
        index = faiss.read_index(f"{path}/index.faiss")

        with open(f"{path}/chunks.pkl", "rb") as f:
            chunks = pickle.load(f)

        print("Loaded existing index.")
        return index, chunks

    except Exception:
        print("No existing index found.")
        return None, None
def main():
    repo_path = "./repo"

    index, chunks = load_index()

    if index is None or chunks is None:
        print("Building new index...")

        chunks = load_code_files(repo_path)
        print(f"Total chunks: {len(chunks)}")

        index, _ = build_index(chunks)

        save_index(index, chunks)

    while True:
        question = input("\nAsk a question: ")

        results = search_chunks(question, chunks, index)

        context = "\n\n---\n\n".join(
            f"File: {r['file']}\n{r['content']}" for r in results
        )

        answer = query_llm(context, question)

        print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()