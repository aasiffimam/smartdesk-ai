"""LLM-based re-ranking on top of hybrid (dense + BM25) search.

Hybrid search fuses two independent per-document scores -- dense cosine
similarity and BM25 term overlap -- neither of which ever looks at the
question and a candidate answer together. That is enough for almost every
question in the knowledge base (see the 12-question escalation-gap eval
and the 30-question answerable sample this was checked against), but it
breaks down for near-duplicate KB entries that differ in one scope detail:
e.g. a VPN question about international vs domestic use, or a laptop
question about a charger fault vs a battery-health issue. Both candidates
score similarly on their own in exactly these cases, and hybrid's fused
ranking can put the wrong one on top.

A small local cross-encoder (sentence-transformers' MS-MARCO models) was
tried first and did not reliably fix this on either documented case (see
README.md's "Evidence" section): it is trained for general web-passage
relevance, not for distinguishing two near-identical FAQ entries on a
single scope word, and on one case it promoted a completely unrelated
entry to the top instead.
Reusing the groundedness judge's own model (GPT-4o-mini) to pick directly
among the hybrid shortlist fixed both documented failures, at the cost of
one extra LLM call per question instead of a free local model.

Usage:
    python -m retrieval.reranker "some question"
"""

import sys
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from retrieval.hybrid_search import build_hybrid_retriever
from shared.llm_config import MAX_RETRIES, REQUEST_TIMEOUT
from shared.prompt_safety import UNTRUSTED_INPUT_NOTICE

# ingestion.index_kb (imported transitively via hybrid_search) already
# calls load_dotenv() at import time, so OPENAI_API_KEY is available here
# too without a second call.

# Reuses the groundedness judge's model: a cheap model is enough to pick
# among a handful of already-retrieved candidates, and introducing a
# second judge model would add cost without evidence it helps here.
RERANKER_MODEL = "gpt-4o-mini"

# Candidates pulled from hybrid search before re-ranking. Re-ranking a
# single candidate is a no-op, so this must exceed the live gate's k=1.
CANDIDATE_POOL_SIZE = 5


class _RerankPick(BaseModel):
    """Structured output for the re-ranker's choice among the candidates."""

    best_id: str = Field(
        description="The id of the single candidate that most specifically "
        "answers the employee's question."
    )
    reasoning: str = Field(description="A one-sentence justification.")


# Deliberately framed around scope, not topic: two candidates sharing a
# general subject while only one matches the asked scenario is exactly
# the case the cross-encoder failed on, so the prompt calls that out
# directly instead of leaving it implicit.
_RERANK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are picking which ONE candidate knowledge-base entry most "
            "specifically answers an employee's question. Topical closeness "
            "is not enough -- candidates can share a general subject (VPN, "
            "leave, expenses) while only one matches the exact scenario "
            "asked about (for example domestic vs international, or a "
            "charger fault vs a battery health issue). Pick the id of the "
            "entry that matches the specific scenario, not just the topic."
            + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "Question: {question}\n\nCandidates:\n{candidates}"),
    ]
)


@lru_cache(maxsize=1)
def _get_candidate_retriever() -> BaseRetriever:
    """Build (once) a hybrid retriever returning a wider candidate pool.

    Separate from retrieval.answer_or_escalate's own cached retriever:
    re-ranking needs several candidates to choose from, not the single
    top match the gate ultimately acts on.
    """
    return build_hybrid_retriever(k=CANDIDATE_POOL_SIZE)


def _format_candidates(documents: list[Document]) -> str:
    """Render a numbered, id-tagged candidate list for the re-rank prompt."""
    return "\n".join(
        f"[{doc.metadata['id']}] Q: {doc.metadata['question']} "
        f"A: {doc.metadata['answer']}"
        for doc in documents
    )


def rerank(question: str, documents: list[Document]) -> list[Document]:
    """Re-order candidate documents by asking the model which best fits.

    Args:
        question: The employee's question.
        documents: Candidate documents from an upstream retriever, in
            whatever order that retriever returned them.

    Returns:
        The same documents, with the model's chosen best match moved to
        the front and the rest left in their original relative order.
    """
    if len(documents) <= 1:
        return documents

    llm = ChatOpenAI(
        model=RERANKER_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    chain = _RERANK_PROMPT | llm.with_structured_output(_RerankPick)
    pick = chain.invoke(
        {"question": question, "candidates": _format_candidates(documents)}
    )

    chosen = next(
        (doc for doc in documents if doc.metadata["id"] == pick.best_id), None
    )
    if chosen is None:
        # The model returned an id outside the candidate set; keep the
        # original hybrid order rather than silently dropping a document.
        return documents

    rest = [doc for doc in documents if doc is not chosen]
    return [chosen, *rest]


def reranked_top1(question: str) -> Document:
    """Retrieve a wider hybrid candidate pool, then return the re-ranked top pick.

    Args:
        question: The employee's question.

    Returns:
        The candidate the re-ranker judged the best specific match.
    """
    candidates = _get_candidate_retriever().invoke(question)
    return rerank(question, candidates)[0]


if __name__ == "__main__":
    # Allow a quick manual check: python -m retrieval.reranker "<question>"
    user_question = " ".join(sys.argv[1:]) or "How do I reset my password?"
    hybrid_docs = _get_candidate_retriever().invoke(user_question)
    reranked_docs = rerank(user_question, hybrid_docs)
    print(f"Question: {user_question!r}")
    print("Hybrid order:  ", [d.metadata["id"] for d in hybrid_docs])
    print("Reranked order:", [d.metadata["id"] for d in reranked_docs])
