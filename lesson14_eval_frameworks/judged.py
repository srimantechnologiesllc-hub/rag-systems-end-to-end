"""Step 3: Ragas's LLM-judged metrics. Needs OPENAI_API_KEY (the default judge in Ragas's examples).

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/14/
Expected: faithfulness low (Denver is $175, not $250), relevancy high, both context scores high.
"""
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall

Q, ANS = "How much can I spend on a hotel in Denver?", "Up to $250 per night."
CTX = ["Hotels: up to $250 per night in Tier 1 cities (New York, San Francisco, Chicago, Boston) and $175 elsewhere."]
REF = "$175 per night, since Denver is not a Tier 1 city."
client = AsyncOpenAI()
llm, emb = llm_factory("gpt-4o-mini", client=client), embedding_factory("openai", model="text-embedding-3-small", client=client)

print(Faithfulness(llm=llm).score(user_input=Q, response=ANS, retrieved_contexts=CTX).value,
      AnswerRelevancy(llm=llm, embeddings=emb).score(user_input=Q, response=ANS).value,
      ContextPrecision(llm=llm).score(user_input=Q, reference=REF, retrieved_contexts=CTX).value,
      ContextRecall(llm=llm).score(user_input=Q, retrieved_contexts=CTX, reference=REF).value)
