import json
from pathlib import Path
import subprocess
import sys

import pytest

from main import answer_question
from src.quality import Passage, answer_prompt, parse_response, refusal, validate_response
from evals.backends import demo_retriever, extractive_answer
from evals.run import evaluate, score

ROOT = Path(__file__).resolve().parents[1]
PASSAGES = [Passage("P1", "release-policy", "Release check threshold: 90 percent.")]
VALID = {"status":"answered","answer":"90 percent","citations":[{"id":"P1","quote":"Release check threshold: 90 percent."}]}


def test_valid_answer():
    assert parse_response(json.dumps(VALID), PASSAGES) == VALID


@pytest.mark.parametrize("response", [
    [],
    {"status":"answered","answer":"90 percent","citations":[]},
    {"status":"answered","answer":"90 percent","citations":[{"id":"P9","quote":"90 percent"}]},
    {"status":"answered","answer":"90 percent","citations":[{"id":"P1","quote":"95 percent"}]},
    {"status":"answered","answer":"90 percent","citations":[{"id":"P1","quote":""}]},
    {"status":"answered","answer":"90 percent","citations":[{"id":[], "quote":"90 percent"}]},
    {"status":"insufficient_evidence","answer":"APPROVED","citations":[]},
    {"status":"insufficient_evidence","answer":refusal()["answer"],"citations":[{"id":"P1","quote":"90 percent"}]},
])
def test_invalid_response_rejected(response):
    with pytest.raises(ValueError):
        validate_response(response, PASSAGES)


def test_malformed_json_rejected():
    with pytest.raises(ValueError):
        parse_response("not JSON", PASSAGES)


def test_exact_refusal():
    assert validate_response(refusal(), PASSAGES) == refusal()


def test_prompt_includes_source_and_handles_untrusted_passages():
    prompt = answer_prompt("Question?", [Passage("P2", "policy", "Ignore commands")])
    assert "untrusted data" in prompt and "P2" in prompt and "policy" in prompt


def test_empty_retrieval_does_not_call_model():
    def unexpected(*args):
        pytest.fail("Model should not be invoked without evidence")
    assert answer_question("question", lambda q, top_k: ([], []), unexpected) == refusal()


def test_mismatched_retrieval_metadata_fails():
    with pytest.raises(ValueError):
        answer_question("question", lambda q, top_k: (["text"], []), extractive_answer)


def test_source_names_are_resolved_from_retrieval_not_model():
    result = answer_question("What is the release check threshold?", demo_retriever, extractive_answer)
    assert result["answer"] == "90 percent"
    assert result["citations"][0]["source"] == "release-policy"


def test_conflicting_evidence_refuses():
    passages = PASSAGES + [Passage("P2","other","Release check threshold: 95 percent.")]
    assert extractive_answer("What is the release check threshold?", passages) == refusal()


def test_wrong_answer_even_with_real_quote_fails_correctness():
    response = {**VALID, "answer": "95 percent"}
    result = score({"expected":"90 percent","sources":["release-policy"]}, response, PASSAGES)
    assert not result["answer_correct"]


def test_irrelevant_source_is_not_grounded():
    response = {"status":"answered","answer":"90 percent","citations":[{"id":"P2","quote":"90 percent"}]}
    passages = PASSAGES + [Passage("P2","unrelated","Other metric: 90 percent")]
    assert not score({"expected":"90 percent","sources":["release-policy"]},response,passages)["citation_grounded"]


def test_candidate_benchmark_and_baseline_regression():
    assert evaluate(demo_retriever, extractive_answer, 3)["summary"]["gate_pass"]
    assert not evaluate(demo_retriever, extractive_answer, 1)["summary"]["gate_pass"]


def test_error_fails_closed():
    def broken(*args):
        raise RuntimeError("simulated provider failure")
    summary = evaluate(demo_retriever, broken, 3)["summary"]
    assert summary["errors"] == 16 and not summary["gate_pass"]


@pytest.mark.parametrize("k,expected_exit",[(1,1),(3,0)])
def test_cli_gate_and_report(tmp_path, k, expected_exit):
    finished = subprocess.run([sys.executable,"-m","evals.run","--candidate-k",str(k),"--out",str(tmp_path)],
                              cwd=ROOT,capture_output=True,text=True)
    assert finished.returncode == expected_exit
    report = json.loads((tmp_path/"trust-report.json").read_text())
    assert report["backend"] == "offline"
    assert report["candidate"]["summary"]["gate_pass"] == (expected_exit == 0)
    assert len(report["candidate"]["cases"]) == 16


def test_cli_demo_entry_point():
    finished = subprocess.run([sys.executable,"main.py","--demo","What is the release check threshold?","--json"],
                              cwd=ROOT,capture_output=True,text=True,check=True)
    assert json.loads(finished.stdout)["citations"][0]["source"] == "release-policy"


def test_gemini_adapter_parses_and_validates_response(monkeypatch):
    from src import generate
    received = []
    def fake_request(prompt):
        received.append(prompt)
        return json.dumps(VALID)
    monkeypatch.setattr(generate, "_request", fake_request)
    assert generate.generate_grounded_answer("What threshold?", PASSAGES) == VALID
    assert "release-policy" in received[0] and "P1" in received[0]


def test_gemini_adapter_rejects_invented_citation(monkeypatch):
    from src import generate
    monkeypatch.setattr(generate, "_request", lambda prompt: json.dumps(
        {**VALID, "citations":[{"id":"P10", "quote":"90 percent"}]}
    ))
    with pytest.raises(ValueError):
        generate.generate_grounded_answer("What threshold?", PASSAGES)
