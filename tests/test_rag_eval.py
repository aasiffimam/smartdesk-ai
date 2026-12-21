"""Quantitative RAG evaluation for SmartDesk AI's answer-or-escalate gate.

Two complementary checks, replacing an informal "run it and eyeball the
output" regression pass with named, documented metrics and explicit
numeric thresholds:

  1. Escalation accuracy: a plain assertion that the 12 held-out
     escalation-gap questions (deliberately absent from the KB) all still
     escalate. There is no generated answer to score in this case, so a
     DeepEval metric does not apply -- the correctness being checked is
     "did the gate correctly produce no answer", not answer quality.
  2. Answer quality: DeepEval's AnswerRelevancyMetric and FaithfulnessMetric
     on a curated set of answerable questions. The sample deliberately
     includes the two near-duplicate-pair cases hybrid search originally
     mis-ranked and retrieval.reranker now fixes (see README.md's
     "Evidence" section), not just easy cases, so a regression in either
     feature shows up here.

A note on FaithfulnessMetric specifically: SmartDesk AI's gate is
extractive, not generative -- the "answer" it returns is a KB entry's
stored answer text verbatim, never an LLM-synthesised rewrite of it. That
means actual_output and retrieval_context are the same text by
construction, so FaithfulnessMetric will read as close to its maximum
score here; it cannot catch much on this architecture, since there is no
generation step for an unsupported claim to sneak into. It is kept
anyway, documented rather than dropped, in case a future change (e.g. an
LLM paraphrasing the stored answer) introduces exactly the generation
step this metric exists to check.

A note on the AnswerRelevancyMetric threshold (0.6, not DeepEval's usual
0.7 default): repeated runs of "How do I reset my password?" against its
own unchanged, correct KB answer scored 0.67 and 0.83 across separate
judge calls -- the gate's retrieval and routing are fully deterministic
(the same KB entry, verbatim, every time), so this is the LLM judge's own
run-to-run variance, not a quality regression. It penalises the answer's
legitimate fallback clause ("if locked out, contact the Helpdesk") as an
off-topic tangent on some runs but not others. 0.6 was chosen empirically,
just below the lowest score observed for this genuinely correct answer
across repeated runs, in the same spirit as this project's other
empirically calibrated thresholds (see RETRIEVAL_THRESHOLD and
CACHE_SIMILARITY_THRESHOLD) -- see README.md's "Evidence" section for
the measurements.

Usage:
    pytest tests/test_rag_eval.py -v
"""

import json
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from retrieval.answer_or_escalate import Action, answer_or_escalate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAP_PATH = PROJECT_ROOT / "KnowledgeBase" / "escalation_eval_skynet.json"

# A fixed, cheap judge model for every metric, independent of whichever
# model answer_or_escalate itself happens to use internally, so the
# evaluation is not graded by the exact component it is checking.
EVAL_MODEL = "gpt-4o-mini"

# Two easy baseline questions, plus the two near-duplicate-pair cases
# hybrid search originally mis-ranked and two more exercising the other
# crafted pairs -- the harder half of the KB, not a cherry-picked sample.
ANSWERABLE_QUESTIONS = [
    "How do I reset my password?",
    "What is the notice period for resignation?",
    "I'll be working remotely from another country next month, need VPN access",
    "My laptop charger is working but something feels off with charging, it does not last long unplugged",
    "My design team needs Photoshop access for everyone, how do we set that up?",
    "I have a surgery scheduled for next month and need to arrange time off in advance",
]


def test_escalation_accuracy():
    """All 12 escalation-gap questions must still escalate, not be answered.

    These topics are deliberately absent from the KB; a generated answer
    for any of them would be a hallucination, not a graded-quality answer,
    so this is a plain pass/fail assertion rather than a DeepEval metric.
    """
    gap_questions = json.loads(GAP_PATH.read_text(encoding="utf-8"))
    missed = [
        gap["question"]
        for gap in gap_questions
        if answer_or_escalate(gap["question"]).action != Action.ESCALATE
    ]
    assert not missed, f"Should have escalated but answered: {missed}"


@pytest.mark.parametrize("question", ANSWERABLE_QUESTIONS)
def test_answer_quality(question):
    """Score a gate answer's relevancy and faithfulness against its matched KB entry.

    Answer relevancy checks the returned text actually addresses the
    question asked rather than a related-but-off-target entry -- the
    same thing the gate's own groundedness judge checks, scored here by
    an independent, named metric instead.
    """
    result = answer_or_escalate(question)
    assert result.action == Action.ANSWER, f"Expected an answer, got: {result.reason}"

    test_case = LLMTestCase(
        input=question,
        actual_output=result.answer,
        retrieval_context=[result.answer],
    )
    assert_test(
        test_case,
        [
            # 0.6, not 0.7 -- see the module docstring for why.
            AnswerRelevancyMetric(threshold=0.6, model=EVAL_MODEL),
            FaithfulnessMetric(threshold=0.7, model=EVAL_MODEL),
        ],
    )
