"""Two helpers every lesson uses: llm() for one model call, embed() for vectors.

From lesson 3: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/3/
"""
import os
import anthropic
from sentence_transformers import SentenceTransformer

MODEL = os.environ.get("RAG_MODEL", "claude-sonnet-5-5")
_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
_embedder = SentenceTransformer("all-MiniLM-L6-v2")  # small, runs on a laptop


def llm(prompt, system="You are a helpful assistant."):
    msg = _client.messages.create(
        model=MODEL, max_tokens=800, system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")   # skip any thinking blocks


def embed(texts):
    return _embedder.encode(texts, normalize_embeddings=True)
