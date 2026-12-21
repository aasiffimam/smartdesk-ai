"""Builds a persistent Chroma vector index from the SmartDesk knowledge base.

Usage:
    python -m ingestion.index_kb
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

# Load OPENAI_API_KEY (and any other secrets) from the local .env file.
load_dotenv()

# Resolve paths relative to the project root so the script works regardless
# of the directory it is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_PATH = PROJECT_ROOT / "KnowledgeBase" / "knowledge_base_skynet.json"
PERSIST_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "smartdesk_kb"
EMBEDDING_MODEL = "text-embedding-3-small"

# Without an explicit timeout, a stalled connection to the OpenAI API can
# hang indefinitely before the SDK's own default gives up. This is a bulk,
# one-time embedding call (the whole KB in one batch), so the budget is
# longer than the interactive per-question calls elsewhere in the project.
REQUEST_TIMEOUT = 60
MAX_RETRIES = 2


def load_kb_documents(kb_path: Path) -> list[Document]:
    """Load a knowledge-base JSON file into one LangChain Document per entry.

    Args:
        kb_path: Path to the knowledge-base JSON file. Each entry must have
            id, category, topic, question, and answer fields.

    Returns:
        A list of Document objects, one per knowledge-base entry, with the
        question and answer combined into page_content and the original
        fields preserved as metadata.
    """
    # Read the raw knowledge-base entries from disk.
    with open(kb_path, encoding="utf-8") as f:
        entries = json.load(f)

    documents = []
    for entry in entries:
        # One chunk per Q&A pair: concatenate question and answer so the
        # embedding captures both the intent and the content of the answer.
        content = f"Question: {entry['question']}\nAnswer: {entry['answer']}"
        # Keep the original fields as metadata so the retriever can return
        # the clean answer text and filter/group by category or topic later.
        metadata = {
            "id": entry["id"],
            "category": entry["category"],
            "topic": entry["topic"],
            "question": entry["question"],
            "answer": entry["answer"],
        }
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def build_index(
    kb_path: Path = KB_PATH,
    persist_dir: Path = PERSIST_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """Embed a knowledge-base file and persist it as a Chroma collection.

    Args:
        kb_path: Path to the knowledge-base JSON file to index.
        persist_dir: Directory where the Chroma collection is persisted.
        collection_name: Name of the Chroma collection to create or update.

    Returns:
        The Chroma vector store containing the indexed documents.
    """
    documents = load_kb_documents(kb_path)
    # Reuse each entry's own id as the Chroma document id, so re-running the
    # script updates existing entries in place instead of duplicating them.
    ids = [doc.metadata["id"] for doc in documents]

    # Embed and persist in one call: Chroma.from_documents creates the
    # collection if it does not exist yet and writes it to persist_dir.
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES
    )
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_dir),
        ids=ids,
    )

    print(f"Indexed {len(documents)} entries from {kb_path.name}")
    print(f"Persisted to {persist_dir} (collection: {collection_name})")
    return vectorstore


if __name__ == "__main__":
    # Allow the module to be run directly: python -m ingestion.index_kb
    build_index()
