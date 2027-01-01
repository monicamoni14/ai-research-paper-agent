from vector_database import search_chunks
from llm_connector import generate_response


def get_neighboring_chunks(collection, source, chunk_index, window=1):

    # Retrieve documents belonging to the same research paper.
    results = collection.get(
        where={"source": source},
        include=["documents", "metadatas"]
    )

    neighboring_chunks = []

    for document, metadata in zip(
        results["documents"],
        results["metadatas"]
    ):

        index = metadata["chunk_index"]

        if chunk_index - window <= index <= chunk_index + window:
            neighboring_chunks.append((index, document))

    return neighboring_chunks


def generate_rag_answer(
    collection,
    model,
    user_question,
    source_filter=None
):

    if not isinstance(user_question, str) or not user_question.strip():
        raise ValueError("Question cannot be empty.")

    # STEP 1: Generate query embedding

    query_embedding = model.encode(
        user_question,
        convert_to_numpy=True
    )

    # STEP 2: Retrieve relevant chunks

    if source_filter:

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(5, collection.count()),
            where={"source": source_filter},
            include=["documents", "metadatas", "distances"]
        )

    else:

        results = search_chunks(
            collection,
            query_embedding,
            n_results=5
        )

    if results is None or not results["documents"][0]:
        return {
            "answer": "No relevant research information was found.",
            "retrieved_chunks": []
        }

    retrieved_chunks = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]
    distances = results["distances"][0]

    # STEP 3: Retrieve neighboring chunks

    all_chunks = {}

    for metadata in retrieved_metadata[:2]:

        source = metadata["source"]
        chunk_index = metadata["chunk_index"]

        neighbor_results = get_neighboring_chunks(
            collection,
            source,
            chunk_index,
            window=1
        )

        for index, document in neighbor_results:

            all_chunks[(source, index)] = document

    # STEP 4: Sort retrieved chunks

    sorted_chunks = sorted(
        all_chunks.items(),
        key=lambda item: (item[0][0], item[0][1])
    )

    # STEP 5: Limit context size

    MAX_CONTEXT_CHARS = 5000

    context_parts = []
    current_length = 0

    for (source, index), document in sorted_chunks:

        remaining = MAX_CONTEXT_CHARS - current_length

        if remaining <= 0:
            break

        selected_document = document[:remaining]

        context_parts.append(
            f"Source: {source}\n"
            f"Chunk Index: {index}\n"
            f"{selected_document}"
        )

        current_length += len(selected_document)

    context = "\n\n".join(context_parts)

    # STEP 6: Construct the LLM prompt

    prompt = f"""
You are an AI research assistant.

Answer the user's question using only the research
context provided below.

Instructions:
1. Include relevant technical details and numerical values.
2. Do not invent or assume information.
3. Distinguish optimizer settings from regularization techniques.
4. If information is missing, clearly state that it is
   not available in the provided context.

Research Context:

{context}

User Question:

{user_question}

Answer:
"""

    # STEP 7: Generate answer using Gemma

    answer = generate_response(prompt)

    return {
        "answer": answer,
        "retrieved_chunks": [
            {
                "source": metadata["source"],
                "chunk_index": metadata["chunk_index"],
                "distance": float(distance)
            }
            for metadata, distance in zip(
                retrieved_metadata,
                distances
            )
        ]
    }