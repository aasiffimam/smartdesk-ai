"""Assembles the SmartDesk AI LangGraph agent.

Every turn enters through input_guard, which rejects an over-long message
or a thread sending turns too fast before anything else runs (see its
docstring). Past that guard there are four paths per turn: a fresh
message is classified as a new question or a status check; a reply to
"what's your email?" is routed straight to collect_email and then resumes
whichever action was waiting on it; a reply to "you already have a
similar ticket open, create a new one anyway?" is routed straight to
confirm_duplicate_override; and a reply to a drafted ticket's "shall I go
ahead?" prompt is routed straight to confirm_ticket, which is the only
place a ticket is actually filed in Jira -- handle_question only ever
drafts and previews or asks about one.
A SQLite-backed checkpointer keeps this state -- the employee's email, any
pending question, an unconfirmed ticket draft, input_guard's own recent-
turn timestamps -- alive across turns of the same thread_id, and across a
process restart, not just in-process: the
state for a given thread_id is only ever lost if conversation_state.db
itself is deleted. This is thread-level durability; agent.employee_memory
is the separate, email-keyed store for recognising a *returning* employee
across different thread_ids entirely -- see that module's docstring.
"""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent import nodes
from agent.state import SmartDeskState

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DB_PATH = PROJECT_ROOT / "conversation_state.db"


def build_graph():
    """Build and compile the SmartDesk AI conversation graph.

    Returns:
        A compiled LangGraph app. Invoke it with a config containing a
        stable "thread_id" per conversation so the checkpointer can keep
        that session's state between calls -- and, since the checkpointer
        is SQLite-backed, between separate runs of this process too, as
        long as the same thread_id is reused.
    """
    graph = StateGraph(SmartDeskState)

    graph.add_node("input_guard", nodes.input_guard)
    graph.add_node("classify_intent", nodes.classify_intent_node)
    graph.add_node("collect_email", nodes.collect_email)
    graph.add_node("handle_question", nodes.handle_question)
    graph.add_node("check_status", nodes.check_status)
    graph.add_node("confirm_duplicate_override", nodes.confirm_duplicate_override)
    graph.add_node("confirm_ticket", nodes.confirm_ticket)

    # input_guard is an unconditional entry point: it always runs first.
    # What runs after it is the actual branch: "end" when input_guard
    # rejected this turn; otherwise a reply to an outstanding "what's your
    # email?" prompt skips intent classification entirely, and so does a
    # reply to "create a new ticket anyway?" or to a drafted ticket's
    # "shall I go ahead?" prompt.
    graph.set_entry_point("input_guard")
    graph.add_conditional_edges(
        "input_guard",
        nodes.route_after_guard,
        {
            "end": END,
            "classify_intent": "classify_intent",
            "collect_email": "collect_email",
            "confirm_duplicate_override": "confirm_duplicate_override",
            "confirm_ticket": "confirm_ticket",
        },
    )

    graph.add_conditional_edges(
        "classify_intent",
        nodes.route_from_intent,
        {"handle_question": "handle_question", "check_status": "check_status"},
    )
    graph.add_conditional_edges(
        "collect_email",
        nodes.route_from_collect_email,
        {
            "handle_question": "handle_question",
            "check_status": "check_status",
            "end": END,
        },
    )

    graph.add_edge("handle_question", END)
    graph.add_edge("check_status", END)
    graph.add_edge("confirm_duplicate_override", END)
    graph.add_edge("confirm_ticket", END)

    # check_same_thread=False: the connection is held open for the life of
    # this process and SqliteSaver serialises its own access to it, same
    # as any other long-lived sqlite3 connection used from one thread.
    connection = sqlite3.connect(str(CHECKPOINT_DB_PATH), check_same_thread=False)
    return graph.compile(checkpointer=SqliteSaver(connection))
