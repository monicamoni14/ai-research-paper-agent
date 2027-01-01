import hashlib
from pathlib import Path

import chromadb

from pdf_reader import extract_text_from_pdf
from text_processor import clean_text, split_text_into_chunks
from embedding_generator import load_embedding_model, generate_embeddings


PROJECT_ROOT = Path(__file__).resolve().parent
CHROMA_DB_PATH = PROJECT_ROOT / "chroma_db"


def get_collection(client, collection_name="research_papers_full"):
    return client.get_or_create_collection(name=collection_name)


def store_chunks(collection, chunks, embeddings, source):

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have equal lengths.")

    if not chunks:
        raise ValueError("No chunks available to store.")

    if not source:
        raise ValueError("Source must not be empty.")

    # Generate unique IDs for each research paper.
    source_hash = hashlib.sha256(
        str(source).encode("utf-8")
    ).hexdigest()[:16]

    ids = [
        f"{source_hash}_chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": str(source),
            "chunk_index": i
        }
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return collection.count()


def search_chunks(collection, query_embedding, n_results=3):

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    total_documents = collection.count()

    if total_documents == 0:
        return None

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(n_results, total_documents)
    )

    return results


def main():

    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH)
    )

    print("ChromaDB connected successfully!")

    collection = get_collection(client)

    pdf_path = PROJECT_ROOT / "samplePaperForProject.pdf"

    extracted_text = extract_text_from_pdf(pdf_path)
    cleaned_text = clean_text(extracted_text)

    chunks = split_text_into_chunks(
        cleaned_text,
        chunk_size=1500,
        overlap=200
    )

    if not chunks:
        raise ValueError("No text chunks were generated.")

    model = load_embedding_model()

    embeddings = generate_embeddings(chunks, model)

    total_documents = store_chunks(
        collection,
        chunks,
        embeddings,
        pdf_path.name
    )

    print("Embedding generation completed!")
    print("Total embeddings:", len(embeddings))
    print("Embedding shape:", embeddings.shape)
    print("Total documents in collection:", total_documents)

    query = input("\nEnter your research question: ").strip()

    if not query:
        raise ValueError("Research question cannot be empty.")

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    results = search_chunks(
        collection,
        query_embedding,
        n_results=3
    )

    print("\n========== SEMANTIC SEARCH RESULTS ==========")

    if results is None:
        print("No documents available.")
        return

    for i, document in enumerate(results["documents"][0]):

        print(f"\nResult {i + 1}")
        print("\nDocument:")
        print(document)
        print("\nDistance:")
        print(results["distances"][0][i])
        print("\nMetadata:")
        print(results["metadatas"][0][i])


if __name__ == "__main__":
    main()