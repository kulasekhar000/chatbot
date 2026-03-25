from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
import os

# Load documents from folder
def load_documents(folder="data"):
    texts = []
    for file in os.listdir(folder):
        if file.endswith(".txt"):
            with open(os.path.join(folder, file), "r", encoding="utf-8") as f:
                texts.append(f.read())
    return texts

# Build database
def build_db():
    documents = load_documents()
    
    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    all_chunks = []

    for doc in documents:
        chunks = splitter.split_text(doc)
        all_chunks.extend(chunks)

    embedding = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma.from_texts(all_chunks, embedding)
    
    return db

# Initialize
db = build_db()
llm = Ollama(model="llama3")

print("🤖 Chatbot Ready! Type 'reload' to update data or 'exit' to quit.\n")

# Chat loop
while True:
    query = input("You: ").strip()

    if query.lower() == "exit":
        break

    # 🔥 Reload feature (dynamic update)
    if query.lower() == "reload":
        print("🔄 Reloading data...")
        db = build_db()
        print("✅ Data updated!\n")
        continue

    # Retrieve
    results = db.similarity_search(query, k=3)
    context = " ".join([r.page_content for r in results])

    # Prompt
    prompt = f"""
Answer ONLY from the context.
If not found, say "I don't know".

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    print("\nBot:", response, "\n")