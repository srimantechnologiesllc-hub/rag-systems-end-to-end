"""Step 5: RAG checks as tests that fail the build. Run: deepeval test run test_policy.py

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/14/
test_amount needs no key and fails on purpose (the Denver bug).
test_rag (step 6) needs a judge key, so it is skipped without OPENAI_API_KEY.
"""
import os
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import PatternMatchMetric

CTX = ["Hotels: up to $250 per night in Tier 1 cities (New York, San Francisco, Chicago, Boston) and $175 elsewhere."]

cases = [LLMTestCase(input="Hotel limit in Chicago?", actual_output="Up to $250 per night.",
                     expected_output="$250 per night, since Chicago is a Tier 1 city.", retrieval_context=CTX),
         LLMTestCase(input="Hotel limit in Denver?", actual_output="Up to $250 per night.",
                     expected_output="$175 per night, since Denver is not a Tier 1 city.", retrieval_context=CTX)]


@pytest.mark.parametrize("test_case", cases)
def test_amount(test_case):
    amount = test_case.expected_output.split()[0].replace("$", r"\$")
    assert_test(test_case, [PatternMatchMetric(pattern=rf".*{amount}.*")])


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs a judge model key")
@pytest.mark.parametrize("test_case", cases)
def test_rag(test_case):
    from deepeval.metrics import (FaithfulnessMetric, AnswerRelevancyMetric, ContextualPrecisionMetric,
                                  ContextualRecallMetric, ContextualRelevancyMetric)
    rag_metrics = [FaithfulnessMetric(threshold=0.7), AnswerRelevancyMetric(threshold=0.7),
                   ContextualPrecisionMetric(), ContextualRecallMetric(), ContextualRelevancyMetric()]
    assert_test(test_case, rag_metrics)
