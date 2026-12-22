"""Classifies the employee's latest message as a new question or a status check.

This is the top-level intent router for the SmartDesk AI graph: before any
knowledge-base lookup or ticket logic runs, the agent must first decide
whether the employee is asking something new or checking on a ticket they
already raised.
"""

from enum import Enum

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from shared.llm_config import MAX_RETRIES, REQUEST_TIMEOUT
from shared.prompt_safety import UNTRUSTED_INPUT_NOTICE

# Load OPENAI_API_KEY from the local .env file.
load_dotenv()

# A small, cheap model is enough for this coarse two-way routing decision.
ROUTER_MODEL = "gpt-4o-mini"


class Intent(str, Enum):
    """What the employee's latest message is trying to do."""

    NEW_QUESTION = "new_question"
    STATUS_CHECK = "status_check"


class IntentClassification(BaseModel):
    """Structured output for the top-level intent router."""

    intent: Intent = Field(
        description="NEW_QUESTION if the employee is asking a new IT or "
        "HR question that needs an answer or a ticket. STATUS_CHECK if "
        "they are asking about the status or progress of a ticket they "
        "already raised, e.g. 'what's the status of my ticket' or 'any "
        "update on my request'."
    )


_ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the intent router for SmartDesk AI, an employee "
            "help-desk agent. Classify the employee's latest message as "
            "either NEW_QUESTION or STATUS_CHECK. Default to NEW_QUESTION "
            "unless the message is clearly asking about an existing "
            "ticket's progress." + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "{message}"),
    ]
)


def classify_intent(message: str) -> Intent:
    """Classify an employee's message as a new question or a status check.

    Args:
        message: The employee's latest chat message.

    Returns:
        The classified Intent.
    """
    llm = ChatOpenAI(
        model=ROUTER_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    structured_llm = llm.with_structured_output(IntentClassification)
    chain = _ROUTER_PROMPT | structured_llm
    result = chain.invoke({"message": message})
    return result.intent
