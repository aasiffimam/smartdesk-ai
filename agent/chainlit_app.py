"""Chainlit web chat UI for SmartDesk AI.

The only entrypoint onto the compiled LangGraph app: agent.graph.build_graph()
and every node under agent/nodes.py are invoked here unchanged. A web
deployment serves many concurrent, independent employees at once, so each
browser session gets its own fresh thread_id via Chainlit's per-session
cl.user_session -- the checkpointer (SqliteSaver) still keys all durable
state by that thread_id, so one employee's conversation is never mixed
into another's.

Usage:
    chainlit run agent/chainlit_app.py -w
"""

import traceback
import uuid

import chainlit as cl
from langchain_core.messages import HumanMessage

from agent.graph import build_graph

# Shown instead of letting an unhandled exception (an OpenAI call that
# exhausted its retries, an unreachable Jira API, a missing JIRA_* value
# in .env, ...) surface as a raw error in the chat.
_ERROR_MESSAGE = (
    "I'm sorry, something went wrong on my end while processing that. "
    "Please try again in a moment, or reach out to IT directly if this "
    "keeps happening."
)

# Built once at import time (one process serves every browser session) and
# shared across them: the checkpointer's SqliteSaver already serialises
# concurrent access to its single connection with an internal lock (see its
# docstring), so opening a separate graph/connection per session would add
# nothing but overhead.
_APP = build_graph()

_WELCOME_MESSAGE = (
    "Hello, and welcome! I'm SmartDesk AI, Sky Net Tech Solutions' IT & HR "
    "support assistant.\n\n"
    "Here's how I can help:\n"
    "- Ask me an IT or HR question and I'll look for an answer in our "
    "knowledge base.\n"
    "- If I can't find one, I'll raise a support ticket for you instead.\n"
    "- Already have a ticket? Ask me for its status.\n\n"
    "To get started, just type your question below. If I need to raise or "
    "look up a ticket, I'll ask for your email."
)


@cl.on_chat_start
async def start_chat() -> None:
    """Give this browser session its own thread_id and send a greeting."""
    cl.user_session.set("thread_id", str(uuid.uuid4()))
    await cl.Message(content=_WELCOME_MESSAGE).send()


@cl.on_message
async def handle_message(message: cl.Message) -> None:
    """Run one turn of the SmartDesk AI graph for this browser session.

    _APP.invoke is synchronous (it makes blocking OpenAI/Chroma/Jira calls),
    so it is run off Chainlit's event loop via cl.make_async rather than
    awaited directly -- otherwise one slow turn would stall every other
    employee's session on this server.

    A failure anywhere in the graph (an OpenAI call that exhausted its
    retries, an unreachable Jira API, a missing JIRA_* value) is caught
    here rather than left to surface as a raw error: this is the one
    entrypoint onto the graph, so it is also the one place that needs to
    turn "something broke" into a message the employee can actually read.
    Nothing is reported back to the graph itself on failure -- the turn's
    state update simply never happened, so the next message retries
    cleanly from where the conversation was before this one.
    """
    thread_id = cl.user_session.get("thread_id")
    config = {"configurable": {"thread_id": thread_id}}

    invoke = cl.make_async(_APP.invoke)
    try:
        result = await invoke(
            {"messages": [HumanMessage(content=message.content)]}, config
        )
    except Exception:  # pylint: disable=broad-except
        # Deliberately broad: this boundary must not let any failure --
        # whatever its type -- reach the employee as an unhandled error.
        traceback.print_exc()
        await cl.Message(content=_ERROR_MESSAGE).send()
        return

    reply = result["messages"][-1].content
    await cl.Message(content=reply).send()
