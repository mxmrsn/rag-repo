import os
import re
import requests

CODE_EXTENSIONS = (".cpp", ".cc", ".cxx", ".h", ".hpp")
IGNORE_DIRS = {"build", "out", ".git", "cmake-build-debug", "cmake-build-release"}

def load_code_files(repo_path):
    chunks = []

    for root, dirs, files in os.walk(repo_path):
        # remove ignored dirs
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        for file in files:
            path = os.path.join(root, file)

            if file == "CMakeLists.txt" or file.endswith(CODE_EXTENSIONS):
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()

                    file_chunks = chunk_cpp_code(content, path)
                    chunks.extend(file_chunks)

                except Exception as e:
                    print(f"Error reading {path}: {e}")

    return chunks
def chunk_cpp_code(code, file_path):
    chunks = []

    # Split by class or function-like patterns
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

    chunks = []
    for i in range(0, len(lines), chunk_size):
        chunk = "\n".join(lines[i:i+chunk_size])
        chunks.append({
            "content": chunk,
            "file": file_path
        })

    return chunks
def search_chunks(chunks, query, top_k=3):
    results = []

    query_words = query.lower().split()

    for chunk in chunks:
        text = chunk["content"].lower()
        score = sum(text.count(word) for word in query_words)

        results.append((score, chunk))

    results.sort(reverse=True, key=lambda x: x[0])
    return [r[1] for r in results[:top_k]]
def query_llm(context, question):
    prompt = f"""
You are a senior C++ engineer.

Answer the question using ONLY the provided context.
If unsure, say you don't know.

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
def main():
    repo_path = "./repo"
    chunks = load_code_files(repo_path)

    print(f"Loaded {len(chunks)} chunks")

    while True:
        question = input("\nAsk a question: ")

        results = search_chunks(chunks, question)

        context = "\n\n---\n\n".join(
            f"File: {r['file']}\n{r['content']}" for r in results
        )

        answer = query_llm(context, question)

        print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()