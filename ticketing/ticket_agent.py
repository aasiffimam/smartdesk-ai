"""Agentically drafts a Jira ticket from a conversation, then files it.

Implements the inference side of the ticket-creation brief: rather than
requiring the caller to hand-write a summary, description, category, and
priority, an LLM drafts all four from the employee's question (or a fuller
conversation transcript, once the LangGraph conversation layer exists).
The employee's email is the one field the agent cannot infer -- it is an
identifier, not something present in the text -- so it must still be
collected explicitly (e.g. by the conversational agent asking for it) and
passed in here.

Usage:
    python -m ticketing.ticket_agent "employee@example.com" \
        "I can't connect to the VPN from home, it's been down since this \
        morning and I have a client call in an hour."
"""

import sys
from enum import Enum

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

from shared.llm_config import MAX_RETRIES, REQUEST_TIMEOUT
from shared.prompt_safety import UNTRUSTED_INPUT_NOTICE
from ticketing.jira_client import TicketResult, TicketStatus, create_ticket

# Load OPENAI_API_KEY (and JIRA_*) from the local .env file.
load_dotenv()

# OpenAI's moderation endpoint is free and built for exactly this check, so
# a drafted ticket is screened against it rather than adding another LLM
# judgment call. "omni-moderation-latest" is OpenAI's current moderation
# model, distinct from DRAFTER_MODEL/CONFIRMATION_MODEL above since it is
# not a chat model at all.
MODERATION_MODEL = "omni-moderation-latest"

# The same routing model used for category classification elsewhere in the
# project, reused here so the inferred category stays consistent.
DRAFTER_MODEL = "gpt-4o"

# A small, cheap model is enough for these judgment-style calls (classifying
# a short reply, comparing two short texts), the same reasoning as
# agent.router's intent classifier and retrieval.answer_or_escalate's
# groundedness judge.
CONFIRMATION_MODEL = "gpt-4o-mini"
DUPLICATE_CHECK_MODEL = "gpt-4o-mini"


class Category(str, Enum):
    """The two SmartDesk knowledge-base domains a ticket can belong to."""

    IT_SUPPORT = "IT Support"
    HR_POLICIES = "HR Policies"


class Priority(str, Enum):
    """SmartDesk AI's ticket priority scale, per the ticket-creation brief."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


class TicketDraft(BaseModel):
    """Structured ticket fields inferred by the drafting LLM."""

    summary: str = Field(
        description="A short, one-line ticket title, e.g. 'Unable to "
        "connect to VPN from home'. Under 100 characters."
    )
    description: str = Field(
        description="A detailed description summarising the employee's "
        "situation for a human agent who has not seen the conversation, "
        "including any specifics the employee gave (timing, error "
        "messages, what they already tried)."
    )
    category: Category = Field(
        description="Whether this is an IT Support or HR Policies issue."
    )
    priority: Priority = Field(
        description="Low, Medium, High, or Critical, inferred from "
        "urgency and business impact. Default to Medium unless the text "
        "clearly signals something blocking or time-critical (High or "
        "Critical) or a low-stakes request (Low)."
    )


# The system prompt encodes the same drafting rules the brief lists: a
# short summary, a self-contained description, an inferred category, and
# an inferred (but defaultable) priority.
_DRAFTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are SmartDesk AI's ticket-drafting assistant. The "
            "employee's question could not be answered from the knowledge "
            "base, so you must draft a support ticket for a human agent. "
            "Write a short, specific one-line summary; a clear, "
            "self-contained description that gives the human agent "
            "everything they need without re-asking the employee; infer "
            "the category (IT Support or HR Policies); and infer a "
            "priority level based on urgency and business impact. Write in "
            "a polite, professional, and respectful tone throughout, since "
            "a human agent -- and potentially the employee themselves -- "
            "may read this ticket." + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "Employee question / conversation:\n{conversation}"),
    ]
)


def draft_ticket(conversation: str) -> TicketDraft:
    """Use an LLM to infer the ticket fields from the employee's question.

    Args:
        conversation: The employee's question, or a transcript of the
            conversation so far if more context is available.

    Returns:
        A TicketDraft with the inferred summary, description, category,
        and priority.
    """
    llm = ChatOpenAI(
        model=DRAFTER_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    # with_structured_output binds the Pydantic schema so the response is
    # parsed straight into a TicketDraft instance.
    structured_llm = llm.with_structured_output(TicketDraft)
    chain = _DRAFTER_PROMPT | structured_llm
    return chain.invoke({"conversation": conversation})


def is_flagged(draft: TicketDraft) -> bool:
    """Check a drafted ticket's summary and description for unsafe content.

    Runs once per draft produced -- the initial draft in handle_question
    and again after each revise_ticket_draft call -- before it is ever
    shown to the employee for approval or filed in Jira, since a real
    Jira ticket's description is read by a human agent (and potentially
    the employee's own team, depending on project permissions). This is a
    content-safety check, independent of the existing duplicate check and
    human-approval step, which only ever cover business logic.

    A failure calling the moderation endpoint itself (network error, rate
    limit, etc.) is treated as not flagged rather than blocking ticket
    creation on an unrelated outage: the human approval step already in
    place (confirm_ticket) remains the real gate before anything reaches
    Jira, so this check failing open costs nothing it wasn't already
    accepting.

    Args:
        draft: The ticket draft to check.

    Returns:
        True if OpenAI's moderation endpoint flagged the content, False
        otherwise (including on a moderation-call failure).
    """
    client = OpenAI(timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES)
    text = f"{draft.summary}\n{draft.description}"
    try:
        response = client.moderations.create(model=MODERATION_MODEL, input=text)
    except OpenAIError:
        return False
    return response.results[0].flagged


class DuplicateOverrideIntent(str, Enum):
    """Whether the employee wants a new ticket despite a likely duplicate."""

    PROCEED = "proceed"
    DECLINE = "decline"


class DuplicateOverrideClassification(BaseModel):
    """Structured output for classifying the duplicate-override reply."""

    intent: DuplicateOverrideIntent = Field(
        description="PROCEED if the employee wants a new ticket created "
        "anyway, despite already having a similar one open. DECLINE if "
        "they don't want a new ticket created."
    )


_DUPLICATE_OVERRIDE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "The employee was just told they already have a similar open "
            "support ticket, and asked 'Would you like me to create a new "
            "ticket anyway? (yes/no)'. Classify their reply as PROCEED or "
            "DECLINE." + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "{reply}"),
    ]
)


def classify_duplicate_override_reply(reply: str) -> DuplicateOverrideIntent:
    """Classify a reply to "create a new ticket anyway?" as proceed/decline.

    A separate classifier from classify_confirmation_reply below rather
    than a reuse of it, since that one's prompt describes a different
    question (approving a shown draft) -- reusing it here would judge
    this yes/no against instructions describing the wrong context.

    Args:
        reply: The employee's reply to that yes/no question.

    Returns:
        The classified DuplicateOverrideIntent.
    """
    llm = ChatOpenAI(
        model=CONFIRMATION_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    structured_llm = llm.with_structured_output(DuplicateOverrideClassification)
    chain = _DUPLICATE_OVERRIDE_PROMPT | structured_llm
    result = chain.invoke({"reply": reply})
    return result.intent


class ConfirmationIntent(str, Enum):
    """What the employee's reply to a drafted ticket's preview means."""

    APPROVE = "approve"
    CANCEL = "cancel"
    EDIT = "edit"


class ConfirmationClassification(BaseModel):
    """Structured output for classifying a reply to the ticket preview."""

    intent: ConfirmationIntent = Field(
        description="APPROVE if the employee is agreeing to create the "
        "ticket exactly as shown. CANCEL if they are declining or no "
        "longer want a ticket at all. EDIT if they are asking for any "
        "change to the summary, description, category, or priority before "
        "it is created -- including a reply that agrees but also asks for "
        "a change (e.g. 'yes, but make it high priority'), since the "
        "ticket cannot be created with the old fields once a change has "
        "been requested."
    )


_CONFIRMATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "The employee was just shown a drafted support ticket and asked "
            "'Shall I go ahead and create this ticket? (yes/no)'. Classify "
            "their reply as APPROVE, CANCEL, or EDIT." + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "{reply}"),
    ]
)


def classify_confirmation_reply(reply: str) -> ConfirmationIntent:
    """Classify a reply to the ticket preview as approve, cancel, or edit.

    Args:
        reply: The employee's reply to the "shall I go ahead?" prompt.

    Returns:
        The classified ConfirmationIntent.
    """
    llm = ChatOpenAI(
        model=CONFIRMATION_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    structured_llm = llm.with_structured_output(ConfirmationClassification)
    chain = _CONFIRMATION_PROMPT | structured_llm
    result = chain.invoke({"reply": reply})
    return result.intent


_REVISION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You previously drafted this support ticket:\n"
            "Summary: {summary}\n"
            "Description: {description}\n"
            "Category: {category}\n"
            "Priority: {priority}\n\n"
            "The employee has asked for a change before it is created. "
            "Apply only the change they are asking for, keeping everything "
            "else the same. Write in a polite, professional, and "
            "respectful tone throughout, since a human agent -- and "
            "potentially the employee themselves -- may read this ticket."
            + UNTRUSTED_INPUT_NOTICE,
        ),
        ("human", "{instruction}"),
    ]
)


def revise_ticket_draft(current_draft: dict, instruction: str) -> TicketDraft:
    """Apply an employee's requested change to an already-drafted ticket.

    current_draft is a plain dict (summary/description/category/priority
    as strings) rather than a TicketDraft, since that is how a ticket
    draft is actually held in SmartDeskState -- plain, so it round-trips
    through the LangGraph checkpointer cleanly (see agent.state's
    ticket_draft field docstring).

    Args:
        current_draft: The ticket_draft dict currently held in state.
        instruction: The employee's reply asking for a change, e.g. "make
            it high priority" or "add that this happens every morning".

    Returns:
        A new TicketDraft with the requested change applied.
    """
    llm = ChatOpenAI(
        model=DRAFTER_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    structured_llm = llm.with_structured_output(TicketDraft)
    chain = _REVISION_PROMPT | structured_llm
    return chain.invoke(
        {
            "summary": current_draft["summary"],
            "description": current_draft["description"],
            "category": current_draft["category"],
            "priority": current_draft["priority"],
            "instruction": instruction,
        }
    )


class DuplicateCheck(BaseModel):
    """Structured output for the duplicate-ticket check."""

    is_duplicate: bool = Field(
        description="True only if the new ticket describes the same "
        "underlying issue as one of the employee's existing open tickets, "
        "not merely a similar topic."
    )
    matching_issue_key: str | None = Field(
        default=None,
        description="The issue key of the matching existing ticket, if "
        "is_duplicate is True. None otherwise.",
    )


_DUPLICATE_CHECK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are checking a newly drafted support ticket against an "
            "employee's existing open tickets, to avoid filing a duplicate. "
            "Only flag a duplicate if the new ticket describes the same "
            "underlying problem as an existing one -- not just the same "
            "general topic. For example, two separate VPN complaints on "
            "different days, or a laptop issue and an unrelated monitor "
            "issue, are NOT duplicates." + UNTRUSTED_INPUT_NOTICE,
        ),
        (
            "human",
            "New ticket:\nSummary: {new_summary}\nDescription: "
            "{new_description}\n\nEmployee's existing open tickets:\n"
            "{existing}",
        ),
    ]
)


def check_for_duplicate(
    draft: TicketDraft, existing_tickets: list[TicketStatus]
) -> DuplicateCheck:
    """Check whether a drafted ticket duplicates one of the employee's own.

    Deliberately scoped to a single employee's own open tickets, not an
    org-wide search: a false positive here only costs the employee one
    extra confirmation ("create it anyway?"), while a missed true
    duplicate is no worse than today's behaviour with no check at all --
    the same safe-failure-direction reasoning the semantic cache and
    retrieval gate already use elsewhere in this project.

    Args:
        draft: The newly drafted ticket.
        existing_tickets: The employee's own currently-open tickets, e.g.
            from jira_client.search_tickets_by_email(email, only_open=True).

    Returns:
        A DuplicateCheck. Short-circuits to a non-duplicate result without
        an LLM call if existing_tickets is empty, since there is nothing
        to compare against.
    """
    if not existing_tickets:
        return DuplicateCheck(is_duplicate=False)

    existing_text = "\n\n".join(
        f"{ticket.issue_key}: {ticket.summary}\n{ticket.description}"
        for ticket in existing_tickets
    )
    llm = ChatOpenAI(
        model=DUPLICATE_CHECK_MODEL,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )
    structured_llm = llm.with_structured_output(DuplicateCheck)
    chain = _DUPLICATE_CHECK_PROMPT | structured_llm
    return chain.invoke(
        {
            "new_summary": draft.summary,
            "new_description": draft.description,
            "existing": existing_text,
        }
    )


def create_ticket_agentically(employee_email: str, conversation: str) -> TicketResult:
    """Draft and file a Jira ticket from a conversation, end to end.

    Args:
        employee_email: The employee's email. Must already be collected
            (e.g. by the conversational agent asking for it) before calling
            this function, since it cannot be inferred from the text.
        conversation: The employee's question, or the conversation so far.

    Returns:
        The TicketResult from attempting to create the Jira issue.
    """
    draft = draft_ticket(conversation)
    return create_ticket(
        employee_email=employee_email,
        summary=draft.summary,
        description=draft.description,
        category=draft.category.value,
        priority=draft.priority.value,
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python -m ticketing.ticket_agent <email> <conversation text>")
        sys.exit(1)

    cli_email = sys.argv[1]
    cli_conversation = " ".join(sys.argv[2:])

    cli_draft = draft_ticket(cli_conversation)
    print(f"Summary:     {cli_draft.summary}")
    print(f"Description: {cli_draft.description}")
    print(f"Category:    {cli_draft.category.value}")
    print(f"Priority:    {cli_draft.priority.value}")

    cli_result = create_ticket(
        employee_email=cli_email,
        summary=cli_draft.summary,
        description=cli_draft.description,
        category=cli_draft.category.value,
        priority=cli_draft.priority.value,
    )
    if cli_result.success:
        print(f"Created ticket {cli_result.issue_key}: {cli_result.issue_url}")
    else:
        print(f"Failed to create ticket: {cli_result.error}")
