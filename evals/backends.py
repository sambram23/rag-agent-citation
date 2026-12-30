"""A deterministic offline baseline and optional real Gemini/semantic retrieval."""
import json
import re
from collections import Counter
from pathlib import Path

from src.quality import refusal

ROOT = Path(__file__).parent
STOP = {"a", "an", "the", "is", "what", "who", "of", "to", "in", "and", "for", "when"}
CORPUS = json.loads((ROOT / "corpus.json").read_text(encoding="utf-8"))


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def demo_retriever(question, top_k=3):
    """Simple lexical retrieval, with no reference to benchmark gold answers."""
    query = set(tokens(question))
    ranked = sorted(
        CORPUS,
        key=lambda p: (-sum(Counter(tokens(p["text"]))[t] for t in query), p["source"]),
    )
    chosen = [p for p in ranked if query.intersection(tokens(p["text"]))][:top_k]
    return [p["text"] for p in chosen], [{"source": p["source"]} for p in chosen]


def extractive_answer(question, passages):
    """Offline fixture backend; intentionally not an LLM or a model score.

    Extract a labeled fact only when every label token appears in the question.
    The fixture corpus is limited to concise 'label: value' facts.
    """
    query = set(tokens(question))
    matches = []
    for p in passages:
        for line in re.split(r"(?<=[.!?])\s+", p.text):
            if ":" not in line:
                continue
            label, value = line.split(":", 1)
            label_tokens = set(tokens(label))
            if label_tokens and label_tokens <= query:
                matches.append((len(label_tokens), p, line, value.strip().rstrip(".")))
    if not matches:
        return refusal()
    best = max(m[0] for m in matches)
    matches = [m for m in matches if m[0] == best]
    if len({m[3].lower() for m in matches}) != 1:
        return refusal()
    _, p, quote, value = matches[0]
    return {"status":"answered","answer":value,"citations":[{"id":p.id,"quote":quote}]}


def semantic_retriever():
    """Use the original project's embedding model and isolated Chroma collection."""
    from sentence_transformers import SentenceTransformer
    import chromadb

    model = SentenceTransformer("all-MiniLM-L6-v2")
    collection = chromadb.EphemeralClient().create_collection("fox_eval_fixture")
    collection.add(
        ids=[p["source"] for p in CORPUS],
        documents=[p["text"] for p in CORPUS],
        embeddings=model.encode([p["text"] for p in CORPUS]).tolist(),
        metadatas=[{"source": p["source"]} for p in CORPUS],
    )

    def retrieve(question, top_k=3):
        result = collection.query(
            query_embeddings=model.encode([question]).tolist(),
            n_results=min(top_k, len(CORPUS)),
        )
        return result["documents"][0], result["metadatas"][0]

    return retrieve
