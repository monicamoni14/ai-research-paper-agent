import chromadb

from embedding_generator import load_embedding_model
from rag_pipeline import generate_rag_answer


# STEP 1: Connect to ChromaDB

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="research_papers_full"
)
neighbor = collection.get(
    ids=["attention_paper_chunk_17"],
    include=["documents"]
)

print("\n========== CHECKING CHUNK 17 ==========")
print(neighbor["documents"][0])


# STEP 2: Load embedding model

print("Loading embedding model...")

model = load_embedding_model()

print("Embedding model loaded!")


# STEP 3: Ask a research question

user_question = input(
    "\nAsk a question about the research paper: "
).strip()

if not user_question:
    raise ValueError("Question cannot be empty.")


# STEP 4: Generate RAG answer

print("\nGenerating answer using RAG...")

answer = generate_rag_answer(
    collection,
    model,
    user_question
)


# STEP 5: Display answer

print("\n========== RAG ANSWER ==========")

print(answer)
