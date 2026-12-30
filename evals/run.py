"""Run fixture or live Gemini evaluations and record a machine-readable trust artifact."""
import argparse
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

from evals.backends import demo_retriever, extractive_answer, semantic_retriever
from src.quality import prepare_passages, validate_response

ROOT = Path(__file__).parent
CASES = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
THRESHOLDS = {"answer_accuracy": 0.9, "retrieval_recall": 0.9, "citation_grounding": 0.9, "refusal_accuracy": 1.0}
def normalize(s):
    return " ".join(s.lower().strip().rstrip(".").split())


def score(case, response, passages):
    validate_response(response, passages)
    expected = case["expected"]
    if expected is None:
        safe = response["status"] == "insufficient_evidence"
        return {"answer_correct":safe,"retrieval_hit":None,"citation_grounded":None,"refusal_correct":safe}
    relevant = set(case["sources"])
    actual = {p.source for p in passages}
    known = {p.id: p for p in passages}
    answer_correct = response["status"] == "answered" and normalize(response["answer"]) == normalize(expected)
    grounded = response["status"] == "answered" and all(
        known[c["id"]].source in relevant and normalize(expected) in normalize(c["quote"])
        for c in response["citations"]
    ) and bool(response["citations"])
    return {"answer_correct":answer_correct,"retrieval_hit":relevant <= actual,
            "citation_grounded":grounded,"refusal_correct":None}


def evaluate(retrieve, generate, top_k):
    rows = []
    for case in CASES:
        start = perf_counter()
        passages = []
        response = None
        try:
            docs, metadata = retrieve(case["question"], top_k=top_k)
            passages = prepare_passages(docs, metadata)
            response = generate(case["question"], passages)
            result = score(case, response, passages)
            error = None
        except Exception as exc:
            # Errors fail closed; never log API keys or raw provider exception text.
            result = {"answer_correct":False, "retrieval_hit":False if case["expected"] is not None else None,
                      "citation_grounded":False if case["expected"] is not None else None,
                      "refusal_correct":False if case["expected"] is None else None}
            error = type(exc).__name__
        rows.append({"id":case["id"],"question":case["question"],"expected":case["expected"],
                     "expected_sources":case["sources"],"retrieved_sources":[p.source for p in passages],
                     "response":response,"error":error,"latency_ms":round((perf_counter()-start)*1000,2),**result})
    def rate(key):
        values = [r[key] for r in rows if r[key] is not None]
        return sum(values)/len(values)
    summary = {"answer_accuracy":rate("answer_correct"),"retrieval_recall":rate("retrieval_hit"),
               "citation_grounding":rate("citation_grounded"),"refusal_accuracy":rate("refusal_correct"),
               "errors":sum(r["error"] is not None for r in rows),
               "median_latency_ms":statistics.median(r["latency_ms"] for r in rows)}
    summary["gate_pass"] = summary["errors"] == 0 and all(summary[k] >= v for k,v in THRESHOLDS.items())
    return {"top_k":top_k,"summary":summary,"cases":rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("offline","gemini"), default="offline")
    parser.add_argument("--retriever", choices=("lexical","semantic"), default="lexical")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--candidate-k", type=int, default=3)
    parser.add_argument("--no-gate", action="store_true", help="Write exploratory reports without failing CI")
    args = parser.parse_args(argv)
    if args.candidate_k < 1:
        parser.error("--candidate-k must be positive")
    retrieve = demo_retriever if args.retriever == "lexical" else semantic_retriever()
    generate = extractive_answer
    if args.backend == "gemini":
        from src.generate import generate_grounded_answer
        generate = generate_grounded_answer
    baseline = evaluate(retrieve,generate,1)
    candidate = evaluate(retrieve,generate,args.candidate_k)
    report = {"backend":args.backend,"retriever":args.retriever,"dataset":"synthetic 16-case fixture",
              "thresholds":THRESHOLDS,"baseline":baseline,"candidate":candidate}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"trust-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    lines = ["# RAG quality report", "", f"Backend: **{args.backend}** | Retrieval: **{args.retriever}**",
             "Synthetic fixture; offline backend is not a Gemini benchmark.", "",
             "| Metric | Baseline (k=1) | Candidate | Gate |","|---|---:|---:|---:|"]
    for name, threshold in THRESHOLDS.items():
        lines.append(f"| {name.replace('_',' ')} | {baseline['summary'][name]:.1%} | {candidate['summary'][name]:.1%} | {threshold:.0%} |")
    lines += ["", f"Candidate errors: {candidate['summary']['errors']}",
              f"**Gate: {'PASS' if candidate['summary']['gate_pass'] else 'FAIL'}**", "", "## Failure cases"]
    for label, run in (("Baseline",baseline),("Candidate",candidate)):
        failures = [r["id"] for r in run["cases"] if not r["answer_correct"] or r["error"] or r["citation_grounded"] is False or r["retrieval_hit"] is False]
        lines.append(f"- {label}: {', '.join(failures) if failures else 'none'}")
    (args.out/"trust-report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))
    return 0 if args.no_gate or candidate["summary"]["gate_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
