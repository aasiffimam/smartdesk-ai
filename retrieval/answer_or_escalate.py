"""Decides whether to answer a question from the KB or escalate it.

This is a three-stage gate, with a cache check in front of all three:
  0. Semantic cache: if a near-duplicate of this question was already
     escalated against the current knowledge-base version, that result is
     returned directly (see retrieval.semantic_cache), skipping every
     stage below. Only escalations are ever cached this way, never a
     confident answer -- see retrieval.semantic_cache's module docstring
     for why embedding similarity alone is not safe enough to cache the
     other direction.
  1. Retrieval confidence: the top-1 Chroma similarity score must clear a
     threshold before an answer is even considered. The threshold (0.33)
     was chosen empirically: paraphrased answerable questions scored
     0.35-0.74, with a couple as low as 0.348-0.374; escalation-gap
     questions scored 0.12-0.62, but all except two topical-overlap
     outliers stayed at or below 0.32. 0.33 sits just above that cluster,
     recovering genuine low-scoring answers without admitting any new gap
     question past stage 1; the two outliers are caught by stage 2 instead.
     This gate intentionally still runs on the pure dense score, since
     that is the number the threshold was calibrated against.
  2. Hybrid retrieval + re-rank: the candidate taken forward comes from
     the hybrid (dense + BM25) retriever's top-CANDIDATE_POOL_SIZE results,
     re-ranked by retrieval.reranker so a near-duplicate KB entry that
     only differs in scope (domestic vs international, a charger fault
     vs battery health) doesn't win out just because hybrid fused it to
     the top. See README.md's "Evidence" section for the two real cases
     this was checked against.
  3. Groundedness check: a cheap LLM call confirms the re-ranked top
     candidate actually addresses the question. This catches topically
     similar but unhelpful matches (e.g. a BYOD Wi-Fi question matching a
     company-managed-device procedure) that retrieval and re-ranking
     alone cannot tell apart from a real answer.

Usage:
    python -m retrieval.answer_or_escalate "How do I reset my password?"
"""

import sys
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

from retrieval import semantic_cache
from retrieval.reranker import reranked_top1
from shared.llm_config import MAX_RETRIES, REQUEST_TIMEOUT
from shared.prompt_safety import UNTRUSTED_INPUT_NOTICE

# Load OPENAI_API_KEY (and any other secrets) from the local .env file.
load_dotenv()

# See the module docstring for how this number was derived from the data.
RETRIEVAL_THRESHOLD = 0.33

# A small, cheap model is enough for a yes/no groundedness check, so this
# intentionally differs from the larger model used for category routing.
JUDGE_MODEL = "gpt-4o-mini"
COLLECTION_NAME = "smartdesk_kb"
EMBEDDING_MODEL = "text-embedding-3-small"
PERSIST_DIR = "chroma_db"


class Action(str, Enum):
    """The two possible outcomes of the answer-or-escalate gate."""

    ANSWER = "answer"
    ESCALATE = "escalate"


@dataclass
class GateResult:
    """Outcome of running a question through the answer-or-escalate gate."""

    action: Action
    question: str
    answer: str | None = None
    matched_id: str | None = None
    retrieval_score: float | None = None
    reason: str = ""
    source: str = "pipeline"


class GroundednessCheck(BaseModel):
    """Structured output for the judge step of the gate."""

    answers_question: bool = Field(
        description="True only if the candidate answer directly and "
        "specifically resolves the employee's question."
    )
    reasoning: str = Field(
        description="A one-sentence justification for the judgment."
    )


# The judge is deliberately strict: topical closeness is not enough, the
# candidate answer must address the specific scenario that was asked about.
_JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict groundedness judge for SmartDesk AI. Given an "
            "employee's question and a candidate knowledge-base answer, "
            "decide whether the candidate answer actually and specifically "
            "resolves the question. Being on the same general topic is not "
            "enough: the answer must address what was actually asked. If "
            "the candidate answer covers a related but different scenario "
            "(for example a different device, policy, or scope than the "
            "one asked about), mark it as not answering the question."
            + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "Question: {question}\n\nCandidate answer: {answer}"),
    ]
)


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    """Open the persisted Chroma collection built by ingestion.index_kb.

    Cached for the life of the process: opening a fresh Chroma client
    against this collection has a one-time cost (observed to vary widely,
    from under a second to tens of seconds depending on the host's disk
    I/O) the first time it touches the on-disk index, but is fast on every
    call after that against the same client object. Without this cache,
    every single question would reopen a new client and pay that cost
    again -- the same reasoning already applied to
    retrieval.semantic_cache's cache store and retrieval.reranker's
    candidate retriever.
    """
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(
            model=EMBEDDING_MODEL, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES
        ),
        persist_directory=PERSIST_DIR,
    )


def _store_in_cache(result: GateResult) -> GateResult:
    """Persist a freshly computed ESCALATE result in the semantic cache.

    Every non-cache-hit return path in answer_or_escalate is wrapped in
    this, so a near-duplicate of an escalated question can be served from
    the cache next time instead of rerunning retrieval and the judge. An
    ANSWER is deliberately never cached here: see retrieval.semantic_cache's
    module docstring for the calibration data showing why embedding
    similarity alone cannot safely tell "the same question, reworded"
    apart from "a different, similarly-scoped question" on this KB, and
    why that risk is only acceptable for escalations, not confident answers.

    Args:
        result: The gate result just computed by the pipeline.

    Returns:
        The same result, unchanged, so this can wrap a return statement.
    """
    if result.action == Action.ESCALATE:
        semantic_cache.put(
            semantic_cache.CacheEntry(
                question=result.question,
                action=result.action.value,
                answer=result.answer,
                matched_id=result.matched_id,
                retrieval_score=result.retrieval_score,
                reason=result.reason,
            )
        )
    return result


def _check_groundedness(question: str, answer: str) -> GroundednessCheck:
    """Ask the judge model whether a candidate answer truly resolves a question.

    Args:
        question: The employee's original question.
        answer: The answer text from the closest-matching KB entry.

    Returns:
        A GroundednessCheck with the judgment and a short justification.
    """
    llm = ChatOpenAI(
        model=JUDGE_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    structured_llm = llm.with_structured_output(GroundednessCheck)
    chain = _JUDGE_PROMPT | structured_llm
    return chain.invoke({"question": question, "answer": answer})


def answer_or_escalate(question: str) -> GateResult:
    """Decide whether to answer a question from the KB or escalate it.

    Args:
        question: The raw question text typed by the employee.

    Returns:
        A GateResult: either ANSWER (with the matched KB entry's answer)
        or ESCALATE (meaning a support ticket should be created instead),
        along with the retrieval score and a human-readable reason.
    """
    # Stage 0: semantic cache. A near-duplicate of this exact question,
    # answered against the current KB version, skips every stage below.
    cached = semantic_cache.lookup(question)
    if cached is not None:
        return GateResult(
            action=Action(cached["action"]),
            question=question,
            answer=cached["answer"],
            matched_id=cached["matched_id"],
            retrieval_score=cached["retrieval_score"],
            reason=cached["reason"],
            source="cache",
        )

    vectorstore = _get_vectorstore()

    # Stage 1: retrieval confidence. If the best match isn't close enough,
    # there is nothing in the KB worth checking further.
    results = vectorstore.similarity_search_with_relevance_scores(question, k=1)
    if not results or results[0][1] < RETRIEVAL_THRESHOLD:
        score = results[0][1] if results else None
        return _store_in_cache(
            GateResult(
                action=Action.ESCALATE,
                question=question,
                retrieval_score=score,
                reason=(
                    f"Top retrieval score {score} is below the "
                    f"{RETRIEVAL_THRESHOLD} confidence threshold."
                ),
            )
        )

    _, score = results[0]

    # Stage 2: hybrid retrieval + re-rank. The confidence gate above is
    # dense-score calibrated, but the candidate taken forward to the judge
    # (and ultimately returned as the answer) comes from re-ranking the
    # hybrid retriever's shortlist, so a near-duplicate entry that only
    # differs in scope doesn't win out just because hybrid fused it to the
    # top (see README.md's "Evidence" section).
    top_doc = reranked_top1(question)

    # Stage 3: groundedness. The score cleared the bar, but a topically
    # similar entry can still fail to actually answer the question.
    judgment = _check_groundedness(question, top_doc.metadata["answer"])
    if not judgment.answers_question:
        return _store_in_cache(
            GateResult(
                action=Action.ESCALATE,
                question=question,
                matched_id=top_doc.metadata["id"],
                retrieval_score=score,
                reason=(
                    "Closest KB entry did not actually answer the question: "
                    f"{judgment.reasoning}"
                ),
            )
        )

    return _store_in_cache(
        GateResult(
            action=Action.ANSWER,
            question=question,
            answer=top_doc.metadata["answer"],
            matched_id=top_doc.metadata["id"],
            retrieval_score=score,
            reason=judgment.reasoning,
        )
    )


if __name__ == "__main__":
    # Allow a quick manual check: python -m retrieval.answer_or_escalate "<question>"
    user_question = " ".join(sys.argv[1:]) or "How do I reset my password?"
    gate_result = answer_or_escalate(user_question)
    print(f"Question:  {gate_result.question}")
    print(f"Action:    {gate_result.action.value}")
    print(f"Source:    {gate_result.source}")
    print(f"Score:     {gate_result.retrieval_score}")
    if gate_result.matched_id:
        print(f"Matched:   {gate_result.matched_id}")
    if gate_result.answer:
        print(f"Answer:    {gate_result.answer}")
    print(f"Reason:    {gate_result.reason}")
