# RAG quality report

Backend: **offline** | Retrieval: **lexical**
Synthetic fixture; offline backend is not a Gemini benchmark.

| Metric | Baseline (k=1) | Candidate | Gate |
|---|---:|---:|---:|
| answer accuracy | 87.5% | 100.0% | 90% |
| retrieval recall | 83.3% | 100.0% | 90% |
| citation grounding | 83.3% | 100.0% | 90% |
| refusal accuracy | 100.0% | 100.0% | 100% |

Candidate errors: 0
**Gate: PASS**

## Failure cases
- Baseline: Q01, Q02
- Candidate: none
