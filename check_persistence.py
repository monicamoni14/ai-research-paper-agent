import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

print("Available ChromaDB collections:\n")

collections = client.list_collections()

for collection_info in collections:

    collection = client.get_collection(
    name="research_papers_full"

    )

    print("Collection name:", collection_info.name)
    print("Document count:", collection.count())
    print("---------------------------")