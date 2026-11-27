"""Lab: tracing, evaluating and monitoring with LangSmith.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/28/
Needs, for traces and experiments:
  export LANGSMITH_TRACING=true LANGSMITH_API_KEY=... LANGSMITH_PROJECT=ask-brightline
Without LANGSMITH_API_KEY this runs the assistant once and evaluates locally, sending nothing.
"""
import os
from langsmith import Client, trace, traceable
from rag import llm
from handbook import retrieve
from lesson10_rerank import rerank


@traceable(run_type="retriever")
def retrieve_docs(question: str, keep: int = 3) -> list[str]:
    return [d["text"] for d, _ in rerank(question, retrieve(question, k=10), keep=keep)]


@traceable(run_type="llm")
def generate(question: str, docs: list[str]) -> str:
    return llm(f"Context:\n{chr(10).join(docs)}\n\nQuestion: {question}\nAnswer from the context only.")


@traceable(name="ask_brightline")
def assistant(question: str, keep: int = 3) -> dict:
    docs = retrieve_docs(question, keep)
    return {"answer": generate(question, docs), "contexts": docs}


EXAMPLES = [
    {"inputs": {"question": "How much can I spend on a hotel in Chicago?"},
     "outputs": {"answer": "$250 per night, since Chicago is a Tier 1 city."}},
    {"inputs": {"question": "How much can I spend on a hotel in Denver?"},
     "outputs": {"answer": "$175 per night, since Denver is not a Tier 1 city."}},
]


def amount_correct(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    expected = reference_outputs["answer"].split()[0]          # "$250" or "$175"
    return {"key": "amount_correct", "score": expected in outputs["answer"]}


def ask_with_feedback(client, question):
    with trace(name="ask_brightline", inputs={"question": question}) as root:
        root.outputs = assistant(question)
    return root.outputs, root.id                     # show the answer, keep the trace id


def record_thumbs(client, trace_id, project_id, thumbs_up, comment=""):
    client.create_feedback(key="user_thumbs", score=1 if thumbs_up else 0,
                           trace_id=trace_id, session_id=project_id, comment=comment)


if __name__ == "__main__":
    if not os.environ.get("LANGSMITH_API_KEY"):
        for ex in EXAMPLES:
            out = assistant(ex["inputs"]["question"])
            print(ex["inputs"]["question"], "->", out["answer"][:80], "| amount_correct =",
                  amount_correct(ex["inputs"], out, ex["outputs"])["score"])
    else:
        client = Client()
        if not client.has_dataset(dataset_name="brightline-policy-qa"):
            ds = client.create_dataset(dataset_name="brightline-policy-qa")
            client.create_examples(dataset_id=ds.id, examples=EXAMPLES)
        for keep in (3, 5):   # compare two settings as two experiments
            client.evaluate(lambda x, keep=keep: assistant(x["question"], keep), data="brightline-policy-qa",
                            evaluators=[amount_correct], experiment_prefix=f"keep{keep}")
