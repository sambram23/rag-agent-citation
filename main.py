"""Interactive RAG CLI with checked citation IDs and exact source quotes."""
import argparse
import json

from src.quality import prepare_passages, refusal


def answer_question(question, retriever=None, generator=None, top_k=3):
    if retriever is None:
        from src.retrieve import retrieve
        retriever = retrieve
    if generator is None:
        from src.generate import generate_grounded_answer
        generator = generate_grounded_answer
    documents, metadatas = retriever(question, top_k=top_k)
    passages = prepare_passages(documents, metadatas)
    response = generator(question, passages) if passages else refusal()
    from src.quality import validate_response
    validate_response(response, passages)
    sources = {p.id: p.source for p in passages}
    return {**response, "citations": [
        {**citation, "source": sources[citation["id"]]} for citation in response["citations"]
    ]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--demo", action="store_true", help="Run offline on synthetic passages, no Gemini.")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    question = args.question or input("\nAsk a question: ")
    try:
        if args.demo:
            from evals.backends import demo_retriever, extractive_answer
            result = answer_question(question, demo_retriever, extractive_answer, args.top_k)
        else:
            result = answer_question(question, top_k=args.top_k)
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"Cannot produce a verified answer: {exc}\n")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"\n{result['answer']}")
        for c in result["citations"]:
            print(f"[{c['id']}] {c['source']}: {c['quote']}")


if __name__ == "__main__":
    main()
