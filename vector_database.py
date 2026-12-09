
import chromadb

from pdf_reader import extract_text_from_pdf
from text_processor import clean_text, split_text_into_chunks
from embedding_generator import load_embedding_model, generate_embeddings


# ==========================================
# STEP 1: CONNECT TO CHROMADB
# ==========================================

def get_collection(client, collection_name="research_papers_full"):

    collection = client.get_or_create_collection(
        name=collection_name
    )

    return collection


# ==========================================
# STEP 2: STORE DOCUMENTS IN CHROMADB
# ==========================================

def store_chunks(collection, chunks, embeddings, source):

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have equal lengths.")

    if not chunks:
        raise ValueError("No chunks available to store.")

    ids = [
        f"attention_paper_chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": source,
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


# ==========================================
# STEP 3: SEARCH DOCUMENTS
# ==========================================

def search_chunks(collection, query_embedding, n_results=3):

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if collection.count() == 0:
        return None

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=min(n_results, collection.count())
    )

    return results


# ==========================================
# STEP 4: MAIN PROJECT PIPELINE
# ==========================================

def main():

    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    print("ChromaDB connected successfully!")

    collection = get_collection(client)

    print("Collection created successfully!")

    pdf_path = "samplePaperForProject.pdf"

    extracted_text = extract_text_from_pdf(pdf_path)

    print("\nPDF text extracted successfully!")
    print("Extracted text length:", len(extracted_text))

    cleaned_text = clean_text(extracted_text)

    print("\nText cleaning completed!")
    print("Cleaned text length:", len(cleaned_text))

    chunks = split_text_into_chunks(
        cleaned_text,
        chunk_size=1500,
        overlap=200
    )

    if not chunks:
        raise ValueError("No text chunks were generated.")

    print("\nText chunking completed!")
    print("Total chunks:", len(chunks))

    model = load_embedding_model()

    print("\nEmbedding model loaded successfully!")

    embeddings = generate_embeddings(
        chunks,
        model
    )

    print("\nEmbedding generation completed!")
    print("Total embeddings:", len(embeddings))
    print("Embedding shape:", embeddings.shape)

    total_documents = store_chunks(
        collection,
        chunks,
        embeddings,
        pdf_path
    )

    print("\nAll chunks stored successfully!")
    print("Total documents in collection:", total_documents)

    query = input(
        "\nEnter your research question: "
    ).strip()

    if not query:
        raise ValueError("Research question cannot be empty.")

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    print("\nQuery embedding generated successfully!")

    results = search_chunks(
        collection,
        query_embedding,
        n_results=3
    )

    print("\n========== SEMANTIC SEARCH RESULTS ==========")

    if results is None:
        print("No documents available.")
        return

    for i in range(len(results["documents"][0])):

        print(f"\nResult {i + 1}")

        print("\nDocument:")
        print(results["documents"][0][i])

        print("\nDistance:")
        print(results["distances"][0][i])

        print("\nMetadata:")
        print(results["metadatas"][0][i])

        print("---------------------------------------------")


# ==========================================
# STEP 5: RUN ONLY WHEN EXECUTED DIRECTLY
# ==========================================

if __name__ == "__main__":
    main()
