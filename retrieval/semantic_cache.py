"""Semantic cache for the answer-or-escalate gate.

Employees rarely type identical strings for the same question ("reset my
password" vs "how do I change my password"), so an exact-string cache would
rarely fire. This instead caches by embedding similarity: if a new
question is a near-duplicate (cosine >= CACHE_SIMILARITY_THRESHOLD) of one
already handled, the previously computed result can be returned directly,
skipping hybrid retrieval, re-ranking, and the groundedness judge.

CACHE_SIMILARITY_THRESHOLD was calibrated the same way RETRIEVAL_THRESHOLD
was (see answer_or_escalate's module docstring), by measuring real
embedding similarity scores rather than guessing -- and that measurement
(logged in README.md's "Evidence" section) found something that made the
original design unsafe: true paraphrases of the same question scored as
LOW as 0.63, while two of this KB's deliberately near-duplicate but
differently-scoped entries (e.g. "VPN access while travelling
internationally" vs "...while working from home domestically") scored as
HIGH as 0.78 against each other. No single threshold separates "same
question" from "different question, same topic" on this KB using
embedding similarity alone -- a threshold loose enough to catch real
paraphrases would also merge some of the exact scope-sensitive pairs
retrieval.reranker exists to tell apart.

Because of that, retrieval.answer_or_escalate only ever stores an
ESCALATE result here, never an ANSWER. A false hit on a cached escalation
means, at worst, a question that could have been answered gets escalated
instead -- the same safe failure mode the gate already has without a
cache. A false hit on a cached answer would instead risk confidently
serving the wrong information, which the PRD lists as the system's first
success metric. This module itself stores and reads whatever it is given
and does not enforce that policy, so the restriction is documented at
both ends: here, and at the one call site in answer_or_escalate.py.

Cache entries are tagged with a fingerprint of the knowledge-base file at
write time (kb_version). A lookup only counts as a hit if that fingerprint
still matches the current KB file, so a stale escalation from before a
knowledge-base edit or reindex is never served -- it is simply treated as
a miss instead of needing an active purge step after every reindex.

The cache is a second Chroma collection in the same persisted directory as
the knowledge-base index, so no new infrastructure (e.g. Redis) is needed.
"""

import hashlib
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from ingestion.index_kb import EMBEDDING_MODEL, KB_PATH, PERSIST_DIR
from shared.llm_config import MAX_RETRIES, REQUEST_TIMEOUT

CACHE_COLLECTION_NAME = "smartdesk_semantic_cache"

# See the module docstring for how this was derived and why it is safe
# only because escalate-only caching keeps a false hit's worst case to an
# unnecessary ticket rather than a wrong confident answer. Measured
# scores: true paraphrases ranged 0.63-0.88 (mostly >=0.77); the four
# deliberately near-duplicate-but-different-scenario pairs ranged
# 0.56-0.78. 0.80 sits just above the highest of those four (0.78), so it
# excludes every measured false-merge risk -- at the cost of missing the
# weaker paraphrases below it. That trade favours safety over hit rate,
# unlike the stricter-but-barely-fires 0.95 originally used before this
# calibration pass.
CACHE_SIMILARITY_THRESHOLD = 0.80

# Chroma metadata cannot store None, so a missing optional field is stored
# as this sentinel and converted back to None on read.
_NO_VALUE = ""
_NO_SCORE = -1.0


@lru_cache(maxsize=1)
def _kb_version(kb_path: Path = KB_PATH) -> str:
    """Fingerprint the current knowledge-base file.

    Cached for the life of the process: the KB file does not change while
    the agent is running, so hashing it on every question would be a
    pointless (if cheap) repeated cost.
    """
    return hashlib.sha256(kb_path.read_bytes()).hexdigest()[:12]


@lru_cache(maxsize=1)
def _get_cache_store() -> Chroma:
    """Open (or create) the persisted semantic-cache collection.

    A separate collection from the knowledge base's own, in the same
    persist directory, so a cached question is never mistaken for a KB
    entry by the main retrieval code.
    """
    return Chroma(
        collection_name=CACHE_COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(
            model=EMBEDDING_MODEL, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES
        ),
        persist_directory=str(PERSIST_DIR),
    )


def lookup(question: str) -> Optional[dict]:
    """Check the semantic cache for a near-duplicate of this question.

    Args:
        question: The employee's question.

    Returns:
        A dict with the previously computed action/answer/matched_id/
        retrieval_score/reason fields if a sufficiently similar question
        was already answered against the current knowledge-base version,
        else None.
    """
    store = _get_cache_store()
    # Chroma's default relevance-score formula can return a value outside
    # [0, 1] for a genuinely dissimilar pair and warns when it does; that
    # is expected here (most questions are not near-duplicates of a
    # cached one) and is already handled by the threshold check below, so
    # the warning is suppressed rather than left to print on every miss.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        results = store.similarity_search_with_relevance_scores(question, k=1)
    if not results:
        return None

    doc, score = results[0]
    if score < CACHE_SIMILARITY_THRESHOLD:
        return None
    if doc.metadata.get("kb_version") != _kb_version():
        return None

    return {
        "action": doc.metadata["action"],
        "answer": doc.metadata["answer"] or None,
        "matched_id": doc.metadata["matched_id"] or None,
        "retrieval_score": (
            None
            if doc.metadata["retrieval_score"] == _NO_SCORE
            else doc.metadata["retrieval_score"]
        ),
        "reason": doc.metadata["reason"],
    }


@dataclass
class CacheEntry:
    """The fields of a gate result worth caching.

    A standalone dataclass rather than reusing answer_or_escalate.GateResult
    directly, since that module imports this one -- taking a GateResult
    here would make the import circular.
    """

    question: str
    action: str
    answer: Optional[str]
    matched_id: Optional[str]
    retrieval_score: Optional[float]
    reason: str


def put(entry: CacheEntry) -> None:
    """Record a freshly computed gate result for future near-duplicate questions.

    Args:
        entry: The fields of the gate result to cache.
    """
    store = _get_cache_store()
    store.add_texts(
        texts=[entry.question],
        metadatas=[
            {
                "action": entry.action,
                "answer": entry.answer or _NO_VALUE,
                "matched_id": entry.matched_id or _NO_VALUE,
                "retrieval_score": (
                    _NO_SCORE if entry.retrieval_score is None else entry.retrieval_score
                ),
                "reason": entry.reason,
                "kb_version": _kb_version(),
            }
        ],
    )
