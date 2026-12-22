from vector_database import search_chunks
from llm_connector import generate_response


def get_neighboring_chunks(collection, chunk_index, window=1):

    start_index = max(0, chunk_index - window)
    end_index = chunk_index + window

    ids = [
        f"attention_paper_chunk_{i}"
        for i in range(start_index, end_index + 1)
    ]

    results = collection.get(
        ids=ids,
        include=["documents", "metadatas"]
    )

    return results


def generate_rag_answer(collection, model, user_question):

    # STEP 1: Generate query embedding

    query_embedding = model.encode(
        user_question,
        convert_to_numpy=True
    )

    # STEP 2: Retrieve top 5 relevant chunks

    results = search_chunks(
        collection,
        query_embedding,
        n_results=5
    )

    if results is None:
        return "No research documents are available."

    retrieved_chunks = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]

    if not retrieved_chunks:
        return "No relevant information was retrieved."

    # STEP 3: Retrieve neighboring chunks for top 2 results

    all_chunks = {}

    for metadata in retrieved_metadata[:2]:

        chunk_index = metadata["chunk_index"]

        neighbor_results = get_neighboring_chunks(
            collection,
            chunk_index,
            window=1
        )

        for document, neighbor_metadata in zip(
            neighbor_results["documents"],
            neighbor_results["metadatas"]
        ):

            index = neighbor_metadata["chunk_index"]

            all_chunks[index] = document

    # STEP 4: Sort chunks in original order

    sorted_chunks = sorted(all_chunks.items())

    # STEP 5: Limit context size

    MAX_CONTEXT_CHARS = 5000

    context_parts = []
    current_length = 0

    for index, document in sorted_chunks:

        if current_length + len(document) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(document)
        current_length += len(document)

    context = "\n\n".join(context_parts)

    # STEP 6: Display retrieved context

    print("\n========== RETRIEVED CONTEXT ==========")

    for index, document in sorted_chunks:
        print(f"\nChunk Index: {index}")
        print(document)

    print("\nTotal context characters:", len(context))

    # STEP 7: Display retrieval distances

    print("\n========== RETRIEVAL DISTANCES ==========")

    for distance in results["distances"][0]:
        print(distance)

    # STEP 8: Construct the LLM prompt

    prompt = f"""
You are an AI research assistant.

Answer the user's question using only the research
context provided below.

Instructions:
1. Identify all information relevant to the question.
2. Include important technical details and numerical values.
3. Do not invent or assume information.
4. Distinguish regularization techniques from optimizer
   and learning-rate settings.
5. If information is missing, clearly state that it
   is not available in the provided context.

Research Context:

{context}

User Question:

{user_question}

Answer:
"""

    # STEP 9: Generate answer using Gemma 3

    answer = generate_response(prompt)

    return answer