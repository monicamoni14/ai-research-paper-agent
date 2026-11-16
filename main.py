import numpy as np

from embedding_generator import load_embedding_model, generate_embeddings
from pdf_reader import extract_text_from_pdf
from text_processor import clean_text, split_text_into_chunks

pdf_path = "samplePaperForProject.pdf"

# Step 1: Extract text from PDF

extracted_text = extract_text_from_pdf(pdf_path)

# Step 2: Clean extracted text

cleaned_text = clean_text(extracted_text)

# Step 3: Split text into chunks

chunks = split_text_into_chunks(
cleaned_text,
chunk_size=1500,
overlap=200
)

print("PDF processing completed.")
print("Original text length:", len(extracted_text))
print("Cleaned text length:", len(cleaned_text))
print("Total chunks:", len(chunks))

# Step 4: Load embedding model

model = load_embedding_model()

# Step 5: Generate embeddings

embeddings = generate_embeddings(chunks, model)

print("\nEmbedding generation completed.")
print("Total embeddings:", len(embeddings))
print("Embedding shape:", embeddings.shape)

# Step 6: Get research question

query = input("\nEnter your research question: ").strip()

if not query:
    raise ValueError("Research question cannot be empty.")

# Step 7: Generate query embedding

query_embedding = model.encode(
query,
convert_to_numpy=True
)

# Step 8: Calculate cosine similarity

query_magnitude = np.linalg.norm(query_embedding)

similarity_scores = []

for chunk_embedding in embeddings:
    dot_product = np.dot(query_embedding, chunk_embedding)

    chunk_magnitude = np.linalg.norm(chunk_embedding)

    similarity = dot_product / (
        query_magnitude * chunk_magnitude
    )

    similarity_scores.append(float(similarity))


# Step 9: Rank chunks by similarity

top_k = 3

ranked_indices = np.argsort(similarity_scores)[::-1]

top_indices = ranked_indices[:top_k]

# Step 10: Display retrieved chunks

print("\nTop 3 Relevant Chunks:")

# Step 10: Display retrieved chunks

print("\nTop 3 Relevant Chunks:")

for rank, index in enumerate(top_indices, start=1):
    print(f"\nRank: {rank}")
    print(f"Chunk Number: {index + 1}")
    print(f"Similarity Score: {similarity_scores[index]:.4f}")
    print(f"Content:\n{chunks[index][:500]}")
