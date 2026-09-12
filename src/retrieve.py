from sentence_transformers import SentenceTransformer
import chromadb


client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    name="documents"
)

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def retrieve(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    return documents, metadatas


if __name__ == "__main__":

    question = input(
        "Ask a question: "
    )

    documents, metadatas = retrieve(
        question
    )

    print("\nRelevant information:\n")

    for i, (document, metadata) in enumerate(
        zip(documents, metadatas),
        start=1
    ):

        print(f"--- Result {i} ---")
        print(f"Source: {metadata['source']}")
        print(document)
        print()