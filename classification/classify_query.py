"""Classifies an employee question as IT Support or HR Policies using GPT-4o.

This is the routing step of SmartDesk AI: before a question is sent to
retrieval, it is labelled with the KB domain it most likely belongs to.

Usage:
    python -m classification.classify_query "How do I reset my password?"
"""

import sys
from enum import Enum

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from shared.llm_config import MAX_RETRIES, REQUEST_TIMEOUT
from shared.prompt_safety import UNTRUSTED_INPUT_NOTICE

# Load OPENAI_API_KEY (and any other secrets) from the local .env file.
load_dotenv()

# GPT-4o is used specifically for classification, as requested: it is fast
# and cheap enough for a routing step compared to a larger reasoning model.
CLASSIFIER_MODEL = "gpt-4o"


class Category(str, Enum):
    """The two SmartDesk knowledge-base domains a question can belong to."""

    IT_SUPPORT = "IT Support"
    HR_POLICIES = "HR Policies"


class QueryClassification(BaseModel):
    """Structured output schema returned by the classifier LLM call."""

    category: Category = Field(
        description="Whether the question is about IT Support or HR Policies."
    )
    reasoning: str = Field(
        description="A one-sentence justification for the chosen category."
    )


# System prompt fixes the classifier's task and forces exactly one of the
# two valid categories, even for ambiguous or out-of-scope questions.
_CLASSIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a routing classifier for SmartDesk AI, an employee "
            "help-desk agent. Classify each employee question as either "
            "'IT Support' (technical or systems topics such as passwords, "
            "VPN, hardware, software, email, or security) or 'HR Policies' "
            "(people topics such as leave, payroll, benefits, onboarding, "
            "or conduct). Always choose exactly one category, even if the "
            "question is ambiguous or not something you have information "
            "about." + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "{question}"),
    ]
)


class ScopeCheck(BaseModel):
    """Structured output for whether a question is in scope at all."""

    in_scope: bool = Field(
        description="True if this question is about IT support or HR "
        "policy at Sky Net Tech Solutions, even if the knowledge base "
        "doesn't happen to cover it. False only if the question is "
        "clearly unrelated to workplace IT or HR altogether -- general "
        "knowledge, small talk, or anything that isn't an employee "
        "support matter."
    )


# A separate prompt from the classifier above, which always forces a
# choice between the two valid categories even for an out-of-scope
# question by design (see its own docstring) -- this is the earlier gate
# that decides whether that forced choice should even be asked.
_SCOPE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a scope gate for SmartDesk AI, an employee help-desk "
            "agent that only handles IT Support and HR Policies questions "
            "for Sky Net Tech Solutions employees. Decide whether the "
            "employee's message is in scope at all -- it counts as in "
            "scope even if it is a question the knowledge base might not "
            "cover, as long as it is genuinely an IT or HR matter. Mark it "
            "out of scope only if it is clearly unrelated to being an "
            "employee here, e.g. general knowledge, small talk, or an "
            "unrelated request." + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "{question}"),
    ]
)


def is_in_scope(question: str) -> bool:
    """Check whether a question is an IT/HR matter at all.

    Runs before classify_question and the retrieval gate, so a clearly
    unrelated message (e.g. "what's the weather today?") is declined
    without wastefully running either, and -- more importantly -- without
    drafting a nonsensical support ticket for it. Deliberately biased
    toward answering True: a false "in scope" costs one wasted retrieval
    attempt that was already going to run anyway, while a false "out of
    scope" would wrongly refuse a real employee question.

    Args:
        question: The raw question text typed by the employee.

    Returns:
        True if the question should proceed to the knowledge-base gate;
        False if it should be declined outright.
    """
    llm = ChatOpenAI(
        model=CLASSIFIER_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    structured_llm = llm.with_structured_output(ScopeCheck)
    chain = _SCOPE_PROMPT | structured_llm
    scope_check = chain.invoke({"question": question})
    return scope_check.in_scope


def classify_question(question: str) -> QueryClassification:
    """Classify an employee question as IT Support or HR Policies.

    Args:
        question: The raw question text typed by the employee.

    Returns:
        A QueryClassification holding the chosen category and a short
        justification, produced by GPT-4o via structured output so the
        result is always one of the two valid categories.
    """
    # temperature=0 keeps routing deterministic: the same question should
    # always land in the same category.
    llm = ChatOpenAI(
        model=CLASSIFIER_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    # with_structured_output binds the Pydantic schema to the model so the
    # response is parsed straight into a QueryClassification instance.
    structured_llm = llm.with_structured_output(QueryClassification)
    chain = _CLASSIFIER_PROMPT | structured_llm
    return chain.invoke({"question": question})


if __name__ == "__main__":
    # Allow a quick manual check: python -m classification.classify_query "<question>"
    user_question = " ".join(sys.argv[1:]) or "How do I reset my password?"
    result = classify_question(user_question)
    print(f"Question: {user_question}")
    print(f"Category: {result.category.value}")
    print(f"Reasoning: {result.reasoning}")
