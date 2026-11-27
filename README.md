# RAG systems end to end: code

Runnable Python for every lab in the free course **[RAG systems end to end: from a basic pipeline to production agentic RAG](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/)**.

You build one assistant the whole way through: it answers employee questions from a small company policy handbook (the fictional "Brightline"), with citations. You start with plain Python (about 40 lines, no framework), then add the parts a company needs before trusting it: better chunking, hybrid search, reranking, citation checks, evaluation, access control, injection defences, an agent loop, self-correction, and finally the same system in LangChain, LangGraph and LangSmith.

The lessons explain why each piece exists and what breaks without it. This repo is the code, so you can run it as you read.

## Run it

```bash
python3 --version                  # 3.12 or newer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...       # your own key
python lesson03_pipeline.py
```

The embedding model (`all-MiniLM-L6-v2`) and the reranker run on your laptop's CPU, and download about 180 MB the first time. Answers come from Claude; set `RAG_MODEL` (or `CLAUDE_MODEL` for the LangChain lessons) to use a different model. Each file runs on its own with `python <file>.py`, and later files import the functions earlier lessons built.

Model answers vary from run to run, so your wording will differ from the course. Retrieval scores and the non-model outputs should match it.

## Files, lesson by lesson

| File | What it does | Lesson |
|---|---|---|
| `rag.py` | `llm()` and `embed()`, used everywhere | [3](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/3/) |
| `handbook.py` | The 14 policy snippets and lab 1's `retrieve()` | [3](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/3/), [8](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/8/), [10](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/10/) |
| `lesson03_pipeline.py` | Lab: the smallest RAG pipeline, end to end | [3](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/3/) |
| `lesson06_chunking.py` | Fixed-size vs overlap vs by-heading chunks | [6](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/6/) |
| `lesson08_hybrid.py` | BM25 keyword search, vector search, reciprocal rank fusion | [8](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/8/) |
| `lesson10_rerank.py` | Cross-encoder reranking | [10](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/10/) |
| `lesson11_rewrite.py` | Standalone follow-ups, sub-queries, HyDE | [11](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/11/) |
| `lesson12_grounded.py` | Lab: grounded JSON answers, refusals, a citation checker | [12](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/12/) |
| `lesson13_eval.py` | Recall@k and MRR on an eval set, an LLM faithfulness judge | [13](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/13/) |
| `lesson14_eval_frameworks/` | Lab: metrics by hand, Ragas, DeepEval tests that fail the build | [14](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/14/) |
| `lesson15_troubleshoot.py` | Is it ingestion, retrieval, ranking or generation? | [15](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/15/) |
| `lesson16_access.py` | Filter by the user's groups before ranking | [16](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/16/) |
| `lesson17_injection.py` | A poisoned document, and two layers of defence | [17](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/17/) |
| `lesson20_agent.py` | Lab: an agent that decides when and what to search | [20](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/20/) |
| `lesson21_corrective.py` | Grade results, retry with HyDE, escalate when unsure | [21](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/21/) |
| `lesson22_routing.py` | Route counting questions to SQL instead of vector search | [22](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/22/) |
| `lesson23_numbers.py` | Lab: parse amounts, compute in code, flag unsupported numbers | [23](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/23/) |
| `lesson26_langchain.py` | Lab: the same assistant in LangChain | [26](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/26/) |
| `lesson27_langgraph.py` | Lab: agentic RAG as a LangGraph graph with a rewrite cap | [27](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/27/) |
| `lesson28_langsmith.py` | Lab: tracing, experiments and user feedback in LangSmith | [28](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/28/) |

Lessons without a file here (what RAG is, the types of RAG, document types, production costs, real deployments, the framework landscape, the final checklist) are reading and practice, not code.

## Lesson 14 needs its own environment

The pinned Ragas and DeepEval versions want an older `huggingface-hub` than current `sentence-transformers` does, so installing them into the main environment breaks the other lessons. Use a second one:

```bash
cd lesson14_eval_frameworks
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export RAGAS_DO_NOT_TRACK=true DEEPEVAL_TELEMETRY_OPT_OUT=1   # both send usage data by default
python metrics.py                    # no key needed
deepeval test run test_policy.py     # no key needed; one test fails on purpose
export OPENAI_API_KEY=...            # the default judge model in both frameworks
python judged.py
```

## The course

The [course](https://www.qlearnai.com/c/venky/rag-systems-end-to-end/) is free: 29 lessons with diagrams, quizzes, matching and ordering exercises, and flashcards. It covers what to choose and why, not only how, from picking a chunking strategy to running RAG in production. It's on [QlearnAI](https://www.qlearnai.com/), where you can also turn your own documents into a course.

Found a bug or an output that no longer matches? Open an issue.

## License

MIT. The policy handbook and the company in it are made up.
