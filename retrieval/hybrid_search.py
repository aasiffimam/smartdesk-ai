"""Hybrid (dense + sparse) retrieval example for the SmartDesk knowledge base.

The capstone brief requires at least one retrieval strategy and calls out
hybrid search as a bonus option. ``retrieval.answer_or_escalate`` uses pure
dense (embedding) search; this module adds a sparse BM25 retriever over the
same knowledge base and combines the two with reciprocal-rank fusion via
LangChain's EnsembleRetriever, so exact keyword matches (error codes, portal
names, acronyms) are not lost to embedding similarity alone.

Usage:
    python -m retrieval.hybrid_search
"""

from langchain_chroma import Chroma
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings

from ingestion.index_kb import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KB_PATH,
    PERSIST_DIR,
    load_kb_documents,
)
from shared.llm_config import MAX_RETRIES, REQUEST_TIMEOUT

# ingestion.index_kb already calls load_dotenv() at import time, so
# OPENAI_API_KEY is available here too without a second call.

# Equal weighting: neither signal is trusted more than the other by default.
# Raise the BM25 weight for KB content with lots of exact identifiers
# (ticket IDs, portal names), or the dense weight for paraphrase-heavy KBs.
DENSE_WEIGHT = 0.5
BM25_WEIGHT = 0.5


def build_dense_retriever(k: int = 3) -> BaseRetriever:
    """Build a dense (embedding) retriever over the persisted Chroma index.

    Args:
        k: Number of top matches to return per query.

    Returns:
        A retriever backed by the existing Chroma collection built by
        ingestion.index_kb, so no re-embedding happens here.
    """
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(
            model=EMBEDDING_MODEL, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES
        ),
        persist_directory=str(PERSIST_DIR),
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def build_bm25_retriever(documents: list[Document], k: int = 3) -> BM25Retriever:
    """Build a sparse keyword (BM25) retriever over the KB documents.

    Args:
        documents: The KB entries as LangChain Documents, one per Q&A pair.
        k: Number of top matches to return per query.

    Returns:
        A BM25Retriever scored on exact term overlap rather than embedding
        similarity, so it is unaffected by paraphrasing but strong on exact
        keywords (e.g. "SkyID", "ext. 4100", "BitLocker").
    """
    retriever = BM25Retriever.from_documents(documents)
    retriever.k = k
    return retriever


def build_hybrid_retriever(k: int = 3) -> EnsembleRetriever:
    """Build a dense + BM25 hybrid retriever over the SmartDesk knowledge base.

    Args:
        k: Number of top matches each underlying retriever contributes
            before fusion.

    Returns:
        An EnsembleRetriever that fuses the dense and BM25 rankings with
        reciprocal-rank fusion, weighted by DENSE_WEIGHT and BM25_WEIGHT.
    """
    documents = load_kb_documents(KB_PATH)
    dense_retriever = build_dense_retriever(k=k)
    bm25_retriever = build_bm25_retriever(documents, k=k)
    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[DENSE_WEIGHT, BM25_WEIGHT],
    )


def _print_matches(label: str, docs: list[Document]) -> None:
    """Print a labelled, numbered list of matched KB entries for comparison."""
    print(f"  {label}:")
    for rank, doc in enumerate(docs, start=1):
        print(f"    {rank}. [{doc.metadata['id']}] {doc.metadata['question']}")


def compare_retrievers(question: str, k: int = 3) -> None:
    """Run one query through dense-only, BM25-only, and hybrid retrieval.

    Args:
        question: The query to compare across retrieval strategies.
        k: Number of top matches to show for each strategy.
    """
    documents = load_kb_documents(KB_PATH)
    dense_retriever = build_dense_retriever(k=k)
    bm25_retriever = build_bm25_retriever(documents, k=k)
    hybrid_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[DENSE_WEIGHT, BM25_WEIGHT],
    )

    print(f"Query: {question!r}")
    _print_matches("Dense only", dense_retriever.invoke(question))
    _print_matches("BM25 only", bm25_retriever.invoke(question))
    _print_matches("Hybrid (fused)", hybrid_retriever.invoke(question))
    print()


if __name__ == "__main__":
    # Two deliberately different queries: one paraphrased (favours dense
    # embedding similarity), one built from exact portal/product keywords
    # (favours BM25). Hybrid should do at least as well as the better of
    # the two on each, which is the point of combining them.
    compare_retrievers("I can't get into my account, forgot my login")
    compare_retrievers("SkyID portal MFA YubiKey enroll")
