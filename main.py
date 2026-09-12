from src.retrieve import retrieve
from src.generate import generate_answer


def main():

    question = input("\nAsk a question: ")

    documents, metadatas = retrieve(
        question,
        top_k=3
    )

    context = "\n\n".join(
        documents
    )

    answer = generate_answer(
        question,
        context
    )

    print("\n================ ANSWER ================\n")

    print(answer)

    print("\n=========================================\n")


if __name__ == "__main__":
    main()