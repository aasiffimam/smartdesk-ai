"""LangGraph node and routing functions implementing SmartDesk AI's logic.

Each *_node (or bare) function computes a partial state update; each
route_from_* function reads the state after a node has run and returns the
name of the next node, which is how LangGraph's conditional edges work.
"""

import os
import re
import time
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage

from agent import employee_memory
from agent.router import Intent, classify_intent
from agent.state import SmartDeskState
from classification.classify_query import classify_question, is_in_scope
from retrieval.answer_or_escalate import Action, answer_or_escalate
from ticketing.jira_client import create_ticket, search_tickets_by_email
from ticketing.ticket_agent import (
    ConfirmationIntent,
    DuplicateOverrideIntent,
    check_for_duplicate,
    classify_confirmation_reply,
    classify_duplicate_override_reply,
    draft_ticket,
    is_flagged,
    revise_ticket_draft,
)

# A permissive email pattern, used to pull an address out of a free-form
# reply like "sure, it's jane.doe@example.com" rather than requiring the
# employee to send nothing but the bare address.
_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

_AWAITING_EMAIL_FOR_TICKET = "awaiting_email_for_ticket"
_AWAITING_EMAIL_FOR_STATUS = "awaiting_email_for_status"
_AWAITING_TICKET_CONFIRMATION = "awaiting_ticket_confirmation"
_AWAITING_DUPLICATE_OVERRIDE = "awaiting_duplicate_override"

# Far longer than any genuine question, status check, or ticket-edit
# instruction needs -- guards against one oversized paste inflating the
# cost of every LLM call the turn would otherwise make.
_MAX_INPUT_CHARS = 2000

# Generous enough that no real conversation (even a multi-step ticket-edit
# back-and-forth) ever hits it, but low enough to stop a scripted flood of
# turns rather than a human typing.
_RATE_LIMIT_WINDOW_SECONDS = 60
_RATE_LIMIT_MAX_TURNS = 20

# Optional, unset by default: a cheap sanity check, not real verification
# (see _email_domain_allowed), so leaving it unset keeps today's behaviour
# of accepting any syntactically valid email.
_ALLOWED_EMAIL_DOMAIN = os.getenv("ALLOWED_EMAIL_DOMAIN", "").strip().lower()

# Shown alongside every "what's your email?" prompt so someone testing the
# agent has a ready-made example to type, rather than needing one of their
# own -- especially once ALLOWED_EMAIL_DOMAIN is set and narrows what's
# actually accepted.
_EXAMPLE_EMAIL = f"tester@{_ALLOWED_EMAIL_DOMAIN or 'example.com'}"


def _latest_user_text(state: SmartDeskState) -> str:
    """Return the text of the most recent human message in the state."""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message.content
    return ""


def _extract_email(text: str) -> Optional[str]:
    """Pull the first email address out of a chunk of free-form text."""
    match = _EMAIL_PATTERN.search(text)
    return match.group(0) if match else None


def _format_ticket_preview(draft: dict) -> str:
    """Render a drafted ticket's fields for the employee to review."""
    return (
        "Before I raise this, here's what I'd like to submit:\n\n"
        f"- **Summary:** {draft['summary']}\n"
        f"- **Description:** {draft['description']}\n"
        f"- **Category:** {draft['category']}\n"
        f"- **Priority:** {draft['priority']}\n\n"
        "Shall I go ahead and create this ticket? Reply yes, no, or tell "
        "me what to change."
    )


def input_guard(state: SmartDeskState) -> dict:
    """Reject an over-long message, or a thread sending turns too fast.

    This is the graph's actual entry point (see agent.graph), ahead of
    route_after_guard's branching -- so both checks run before any LLM or
    Jira call, regardless of what the turn would otherwise do (a
    brand-new question, a reply to a pending email/duplicate/ticket
    prompt, anything). Both checks look only at this turn's own message
    and this thread's own recent-turn timestamps; neither depends on, or
    affects, any other thread.
    """
    latest = _latest_user_text(state)

    if len(latest) > _MAX_INPUT_CHARS:
        return {
            "messages": [
                AIMessage(
                    content="That message is too long for me to process "
                    f"(over {_MAX_INPUT_CHARS} characters) -- could you "
                    "shorten it and send it again?"
                )
            ],
            "guard_blocked": True,
        }

    now = time.time()
    recent = [
        t
        for t in state.get("turn_timestamps") or []
        if now - t < _RATE_LIMIT_WINDOW_SECONDS
    ]
    recent.append(now)
    if len(recent) > _RATE_LIMIT_MAX_TURNS:
        return {
            "turn_timestamps": recent,
            "guard_blocked": True,
            "messages": [
                AIMessage(
                    content="You're sending messages faster than I can "
                    "keep up with -- please wait a moment and try again."
                )
            ],
        }

    return {"turn_timestamps": recent, "guard_blocked": False}


def _email_domain_allowed(email: str) -> bool:
    """Check an email's domain against ALLOWED_EMAIL_DOMAIN, if configured.

    This is a cheap sanity check, not real verification -- it only rules
    out an email that obviously isn't a Sky Net Tech Solutions address; it
    cannot confirm the person typing it actually owns that address (doing
    that would need a magic-link or OTP flow, a meaningfully larger
    change). Left unset, the default, every syntactically valid email is
    accepted, same as before this check existed.
    """
    if not _ALLOWED_EMAIL_DOMAIN:
        return True
    return email.lower().endswith(f"@{_ALLOWED_EMAIL_DOMAIN}")


def route_after_guard(state: SmartDeskState) -> str:
    """Pick this turn's node once input_guard has cleared the message.

    If input_guard rejected this turn (too long or too fast), the turn
    ends immediately -- nothing else runs. Otherwise this is the same
    branching the entry point used to do directly, before input_guard
    existed: if a previous turn is still waiting on the employee's email,
    that reply is handled by collect_email instead of being classified as
    a brand-new question. Likewise, a reply to "you already have a similar
    ticket open, create a new one anyway?" is handled by
    confirm_duplicate_override, and a reply to a drafted ticket's "shall I
    go ahead?" prompt is handled by confirm_ticket -- neither is
    reclassified as a new question.
    """
    if state.get("guard_blocked"):
        return "end"
    pending = state.get("pending_action")
    if pending in (_AWAITING_EMAIL_FOR_TICKET, _AWAITING_EMAIL_FOR_STATUS):
        return "collect_email"
    if pending == _AWAITING_DUPLICATE_OVERRIDE:
        return "confirm_duplicate_override"
    if pending == _AWAITING_TICKET_CONFIRMATION:
        return "confirm_ticket"
    return "classify_intent"


def classify_intent_node(state: SmartDeskState) -> dict:
    """Classify a fresh message as a new question or a ticket-status check."""
    latest = _latest_user_text(state)
    intent = classify_intent(latest)
    return {"pending_question": latest, "pending_action": intent.value}


def route_from_intent(state: SmartDeskState) -> str:
    """Send a freshly classified message to the right handler node."""
    if state["pending_action"] == Intent.STATUS_CHECK.value:
        return "check_status"
    return "handle_question"


def collect_email(state: SmartDeskState) -> dict:
    """Extract an email from the employee's reply, if one is present.

    The resulting state is read by route_from_collect_email to decide
    whether to resume the pending action or re-prompt for a valid email.
    A returning employee (recognised by agent.employee_memory across past
    sessions, not just this thread) gets a welcome_back_note for the node
    that resumes next to surface; writing the visit itself to long-term
    memory is left to that same resuming node, once the actual question or
    action for this turn is known.
    """
    latest = _latest_user_text(state)
    email = _extract_email(latest)
    if not email:
        return {
            "messages": [
                AIMessage(
                    content="Sorry, that doesn't look like a valid email "
                    "address -- could you please share it again?"
                )
            ]
        }
    if not _email_domain_allowed(email):
        return {
            "messages": [
                AIMessage(
                    content="That doesn't look like a Sky Net Tech "
                    f"Solutions email address -- could you share your "
                    f"@{_ALLOWED_EMAIL_DOMAIN} email instead?"
                )
            ]
        }

    prior = employee_memory.recall(email)
    update = {"employee_email": email}
    if prior is not None and prior.last_question:
        update["welcome_back_note"] = (
            f'Welcome back! Last time, you asked: "{prior.last_question}" '
        )
    elif prior is not None:
        update["welcome_back_note"] = "Welcome back! "
    return update


def route_from_collect_email(state: SmartDeskState) -> str:
    """Resume whatever action was waiting on the email, or end the turn.

    Ending here means collect_email already sent a re-prompt because the
    reply did not contain a usable email address.
    """
    if not state.get("employee_email"):
        return "end"
    if state["pending_action"] == _AWAITING_EMAIL_FOR_STATUS:
        return "check_status"
    return "handle_question"


def handle_question(state: SmartDeskState) -> dict:
    """Try to answer the pending question from the KB; escalate if unsure.

    A question that isn't an IT/HR matter at all is declined immediately
    (see is_in_scope) without running the retrieval gate or drafting a
    ticket for it. Otherwise, escalation drafts a ticket and, if the
    employee's email is already known, either shows its fields for
    approval directly or -- if it looks like a duplicate of one of the
    employee's own open tickets -- asks a plain yes/no about creating a
    new one anyway first, before showing any draft content
    (confirm_duplicate_override handles that reply). If the email isn't
    known yet, it asks for that first, pausing the turn until the
    employee replies. Either way, nothing is filed in Jira until
    confirm_ticket sees an explicit approval. Whenever the employee's
    email is known (whether from earlier this session or just collected
    this turn), the question is recorded in agent.employee_memory's
    cross-session history.
    """
    question = state["pending_question"]
    welcome_back_note = state.get("welcome_back_note") or ""

    if not is_in_scope(question):
        return {
            "messages": [
                AIMessage(
                    content=welcome_back_note
                    + "I'm SmartDesk AI, and I can only help with IT and "
                    "HR questions for Sky Net Tech Solutions. I'm not able "
                    "to help with that one, but let me know if there's an "
                    "IT or HR topic I can look into!"
                )
            ],
            "pending_action": None,
            "pending_question": None,
            "welcome_back_note": None,
        }

    category = classify_question(question).category.value
    gate_result = answer_or_escalate(question)

    # Internal-only observability notes: the employee is never told an
    # answer came from the cache, same as the matched KB id and the
    # classifier's category are never spoken aloud -- the ticket preview
    # and the final confirmation both show the ticket-drafting LLM's own
    # inferred category instead, since that is the one actually submitted
    # to Jira, and showing two different "category" values to the employee
    # across the preview and the confirmation would be confusing.
    print(f"[debug] classified question as {category}")
    if gate_result.source == "cache":
        print(f"[debug] gate result served from semantic cache (matched: {gate_result.matched_id})")

    employee_email = state.get("employee_email")
    if employee_email:
        employee_memory.remember(employee_email, question=question)

    if gate_result.action == Action.ANSWER:
        return {
            "messages": [AIMessage(content=welcome_back_note + gate_result.answer)],
            "pending_action": None,
            "pending_question": None,
            "welcome_back_note": None,
        }

    if not employee_email:
        return {
            "pending_action": _AWAITING_EMAIL_FOR_TICKET,
            "messages": [
                AIMessage(
                    content="I'm sorry, I don't have a confident answer for "
                    "that in our knowledge base, so I'll raise a support "
                    "ticket for you. Could you please share your email so I "
                    f"can link it to you? (e.g. {_EXAMPLE_EMAIL})"
                )
            ],
        }

    draft = draft_ticket(question)
    if is_flagged(draft):
        return {
            "messages": [
                AIMessage(
                    content=welcome_back_note
                    + "I'm not able to raise a ticket for that -- could "
                    "you rephrase your request without that content? If "
                    "this is urgent, please contact IT or HR directly."
                )
            ],
            "pending_action": None,
            "pending_question": None,
            "welcome_back_note": None,
        }
    ticket_draft = {
        "summary": draft.summary,
        "description": draft.description,
        "category": draft.category.value,
        "priority": draft.priority.value,
    }

    # Checked once, against this employee's own open tickets only, before
    # the first preview -- see ticketing.ticket_agent.check_for_duplicate's
    # docstring for why this stays scoped that way. A later edit to the
    # draft isn't re-checked: edits are normally small corrections to a
    # ticket already known not to duplicate anything, not a new issue.
    open_tickets = search_tickets_by_email(employee_email, only_open=True)
    duplicate = check_for_duplicate(draft, open_tickets)

    if duplicate.is_duplicate:
        return {
            "pending_action": _AWAITING_DUPLICATE_OVERRIDE,
            "ticket_draft": ticket_draft,
            "messages": [
                AIMessage(
                    content=welcome_back_note
                    + f"Heads up -- you already have a similar open "
                    f"ticket, {duplicate.matching_issue_key}. Would you "
                    f"like me to create a new ticket anyway? (yes/no)"
                )
            ],
            "welcome_back_note": None,
        }

    return {
        "pending_action": _AWAITING_TICKET_CONFIRMATION,
        "ticket_draft": ticket_draft,
        "messages": [
            AIMessage(content=welcome_back_note + _format_ticket_preview(ticket_draft))
        ],
        "welcome_back_note": None,
    }


def confirm_duplicate_override(state: SmartDeskState) -> dict:
    """Handle the yes/no reply to "create a new ticket anyway?".

    This only runs when handle_question found a likely duplicate among
    the employee's own open tickets. An approving reply moves on to the
    normal preview-and-confirm step (confirm_ticket) for the draft that
    was already produced; anything else discards the draft without
    showing its content at all, since the employee has already declined
    to proceed past the duplicate warning.
    """
    latest = _latest_user_text(state)
    draft = state["ticket_draft"]
    intent = classify_duplicate_override_reply(latest)

    if intent != DuplicateOverrideIntent.PROCEED:
        return {
            "messages": [
                AIMessage(
                    content="No problem, I won't create a new ticket for "
                    "this. Let me know if you'd like to ask something else."
                )
            ],
            "pending_action": None,
            "pending_question": None,
            "ticket_draft": None,
        }

    return {
        "pending_action": _AWAITING_TICKET_CONFIRMATION,
        "messages": [AIMessage(content=_format_ticket_preview(draft))],
    }


def confirm_ticket(state: SmartDeskState) -> dict:
    """File, revise, or discard the drafted ticket per the employee's reply.

    Nothing is ever sent to Jira until this node sees a reply it classifies
    as an approval of the preview handle_question (or a prior pass through
    this same node) showed. A cancelling reply discards the draft instead
    of guessing at what the employee meant. Any other reply is treated as
    a requested edit: the draft is revised and re-shown, and pending_action
    stays awaiting_ticket_confirmation so the next reply comes back through
    this same node -- the employee can ask for as many changes as they
    like before approving or cancelling.
    """
    latest = _latest_user_text(state)
    draft = state["ticket_draft"]
    intent = classify_confirmation_reply(latest)

    if intent == ConfirmationIntent.CANCEL:
        return {
            "messages": [
                AIMessage(
                    content="No problem, I won't create that ticket. Let me "
                    "know if you'd like to ask something else, or ask again "
                    "if you'd like me to draft a new one."
                )
            ],
            "pending_action": None,
            "pending_question": None,
            "ticket_draft": None,
        }

    if intent == ConfirmationIntent.EDIT:
        revised = revise_ticket_draft(draft, latest)
        if is_flagged(revised):
            return {
                "messages": [
                    AIMessage(
                        content="I can't apply that change -- could you "
                        "rephrase it without that content? Here's the "
                        "ticket as it stood before:\n\n"
                        + _format_ticket_preview(draft)
                    )
                ],
                "pending_action": _AWAITING_TICKET_CONFIRMATION,
                "ticket_draft": draft,
            }
        revised_draft = {
            "summary": revised.summary,
            "description": revised.description,
            "category": revised.category.value,
            "priority": revised.priority.value,
        }
        return {
            "messages": [AIMessage(content=_format_ticket_preview(revised_draft))],
            "pending_action": _AWAITING_TICKET_CONFIRMATION,
            "ticket_draft": revised_draft,
        }

    result = create_ticket(
        employee_email=state["employee_email"],
        summary=draft["summary"],
        description=draft["description"],
        category=draft["category"],
        priority=draft["priority"],
    )
    if result.success:
        content = (
            f"Thank you! I've created ticket {result.issue_key} "
            f"({draft['category']}) and a support agent will follow up "
            f"with you shortly: {result.issue_url}"
        )
    else:
        content = (
            f"I'm sorry, I tried to create a support ticket but ran into an "
            f"error: {result.error}. Please try again shortly, or reach out "
            f"to IT directly if this continues."
        )
    return {
        "messages": [AIMessage(content=content)],
        "pending_action": None,
        "pending_question": None,
        "ticket_draft": None,
    }


def check_status(state: SmartDeskState) -> dict:
    """Look up the employee's tickets by email and report their status.

    Asks for the email first if it is not already known for this session,
    pausing the turn until the employee replies. A status check has no
    "question" of its own to add to agent.employee_memory's history, but
    it still refreshes that this employee was seen.
    """
    employee_email = state.get("employee_email")
    if not employee_email:
        return {
            "pending_action": _AWAITING_EMAIL_FOR_STATUS,
            "messages": [
                AIMessage(
                    content="Sure, I'd be happy to check -- could you "
                    "please share the email you used to raise the ticket? "
                    f"(e.g. {_EXAMPLE_EMAIL})"
                )
            ],
        }

    welcome_back_note = state.get("welcome_back_note") or ""
    employee_memory.remember(employee_email)

    tickets = search_tickets_by_email(employee_email)
    if not tickets:
        content = (
            f"I'm sorry, I couldn't find any tickets raised with "
            f"{employee_email}."
        )
    else:
        lines = [
            f"- {t.issue_key} [{t.status}, {t.priority}]: {t.summary} ({t.issue_url})"
            for t in tickets
        ]
        content = "Of course! Here are your tickets:\n" + "\n".join(lines)

    return {
        "messages": [AIMessage(content=welcome_back_note + content)],
        "pending_action": None,
        "pending_question": None,
        "welcome_back_note": None,
    }
