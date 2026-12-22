"""Shared state schema for the SmartDesk AI LangGraph agent.

A single TypedDict is threaded through every node so that LangGraph's
checkpointer can persist and restore it between turns of the same
conversation (identified by a thread_id).
"""

from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


class SmartDeskState(TypedDict):
    """Conversation state threaded through every node in the graph.

    Attributes:
        messages: The full chat history. The add_messages reducer appends
            new messages rather than overwriting the list, which is what
            lets the checkpointer replay a conversation turn by turn.
        employee_email: The employee's email once collected. Kept for the
            rest of the session so it is only asked for once, and reused
            for both ticket creation and ticket-status lookups.
        pending_action: What the agent is in the middle of doing: None when
            idle, "new_question" or "status_check" right after routing,
            "awaiting_email_for_ticket"/"awaiting_email_for_status" while
            waiting on the employee's email to continue, or
            "awaiting_ticket_confirmation" while waiting on the employee to
            approve a drafted ticket before it is filed.
        pending_question: The question a pending ticket or status action is
            about, kept so it survives across the turn boundary while the
            agent is waiting on the employee for more information.
        ticket_draft: The summary/description/category/priority drafted for
            a not-yet-approved ticket, set by handle_question and consumed
            by confirm_ticket once the employee approves or declines it.
            Stored as a plain dict (not the TicketDraft/Category/Priority
            objects themselves) so it round-trips cleanly through the
            checkpointer.
        welcome_back_note: Set by collect_email, for one turn only, when the
            employee it just identified has a record in agent.employee_memory
            from a previous session. The node that resumes next (handle_question
            or check_status) prepends it to its reply and clears it.
        turn_timestamps: Unix timestamps (seconds) of this thread's recent
            turns, pruned to the rate-limit window on every turn by
            agent.nodes.input_guard. Kept in state (rather than an
            in-memory counter) so the limit is per-thread and survives a
            process restart, consistent with everything else here being
            checkpointed rather than held in a module-level variable.
        guard_blocked: Set by input_guard for the current turn only, when
            the message was rejected for being too long or too fast.
            route_after_guard reads it to end the turn immediately,
            skipping intent classification and every node after it.
    """

    messages: Annotated[list, add_messages]
    employee_email: Optional[str]
    pending_action: Optional[str]
    pending_question: Optional[str]
    ticket_draft: Optional[dict]
    welcome_back_note: Optional[str]
    turn_timestamps: Optional[list[float]]
    guard_blocked: Optional[bool]
