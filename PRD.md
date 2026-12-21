# SmartDesk AI — Product Requirements Document

## Problem

IT and HR support teams are overwhelmed by repetitive queries that already have documented answers (password resets, leave policy, VPN setup, etc.), yet employees keep raising tickets because finding the right document is harder than asking someone. SmartDesk AI is a conversational agent that resolves common IT/HR questions from a curated knowledge base, escalates to a Jira ticket only when it is genuinely unsure, and lets employees check the status of a previously raised ticket by email.

## Goals / Success Metrics

- **Escalation accuracy** — never answer confidently with wrong information. On the held-out 12-question "gap" eval set (topics deliberately absent from the KB), the agent must escalate all 12; it currently does (12/12).
- **Answer grounding** — every answer traces to a specific knowledge-base entry (its id is surfaced internally), and nothing is generated outside the retrieved context. Verified against a 30-question sample of answerable questions spanning both IT and HR after the latest KB expansion (30/30 after one KB wording fix), and now also scored quantitatively: DeepEval's answer relevancy (≥0.6) and faithfulness (≥0.7) metrics pass on all 6 questions in `tests/test_rag_eval.py`, including the two cases hybrid search originally mis-ranked (see [README.md's Evidence section](README.md#evidence) for why relevancy's threshold is 0.6, not DeepEval's usual 0.7).
- **Ticket reliability** — every escalated conversation that provides an employee email produces a correctly labeled Jira ticket (summary, description, category, priority all inferred from the conversation) that can be looked up again later by that same email.

## Scope

### Built today

- **Knowledge base** — 410 Q&A entries for the fictional Sky Net Tech Solutions (400 original + 10 deliberately near-duplicate entries added to stress-test retrieval), indexed in Chroma with OpenAI `text-embedding-3-small` embeddings, one chunk per Q&A pair.
- **Retrieval** — hybrid dense (Chroma) + sparse (BM25) search, fused via LangChain's `EnsembleRetriever`, gated by an empirically tuned similarity threshold (0.33); the hybrid shortlist is then re-ranked by an LLM (GPT-4o-mini) before a GPT-4o-mini groundedness judge rejects topically-similar but non-answering matches.
- **Re-ranking** — fixes two documented cases where hybrid search's fused ranking put the wrong one of two near-duplicate KB entries on top (e.g. domestic vs international VPN access). A `sentence-transformers` cross-encoder was tried first and did not reliably fix either case; an LLM-based re-ranker did. See [README.md's Evidence section](README.md#evidence).
- **Semantic cache** — caches by embedding similarity rather than exact string match, but only ever caches an escalation, never a confident answer, after calibration showed real paraphrase-similarity scores overlap with different-scenario-same-topic scores on this KB (see [README.md's Evidence section](README.md#evidence)).
- **Quantitative evaluation** — `tests/test_rag_eval.py` scores answer relevancy (threshold 0.6) and faithfulness (threshold 0.7) with DeepEval, judged by GPT-4o-mini, on six answerable questions, alongside the existing 12-question escalation-gap assertion. Run via `make eval`.
- **Advanced memory** — a SQLite-backed LangGraph checkpointer (`conversation_state.db`) so a thread's state survives a process restart, not just in-process calls, plus a separate email-keyed store (`agent/employee_memory.py`, `employee_memory.db`) that recognizes a returning employee across entirely different sessions and greets them with what it remembers. See [README.md's Evidence section](README.md#evidence) for why these are two mechanisms, not one.
- **Classification** — GPT-4o routes each question to IT Support or HR Policies.
- **Ticketing** — GPT-4o drafts the ticket's summary, description, category, and priority from the conversation; tickets are created in Jira Cloud via its REST API, tagged with an email-derived label since Jira has no native "reporter by email" field; status lookup queries Jira by that same label via JQL.
- **Jira MCP server** — `ticketing/mcp_server.py` (`make jira-mcp`) exposes the same create/look-up operations as MCP tools over stdio, so any MCP-capable client (Claude Desktop, Claude Code, another agent) can manage Sky Net Tech Jira tickets directly. This is independent of SmartDesk AI's own agent, which still calls the Jira client in-process.
- **Orchestration** — a LangGraph state machine (router → answer-or-escalate / ticket-creation / status-check) with a SQLite-backed checkpointer, so the employee's email and conversation state persist across turns in one session and across a restart of the process.
- **A Chainlit web chat UI** (`agent/chainlit_app.py`, `make ui`) is the single entrypoint onto the graph; each browser session gets its own `thread_id` so multiple employees can use it concurrently without sharing state.
- **Code quality** — PEP 8, full docstrings, inline comments on all logic; pylint 10.00/10 across every package.

### Next milestone (identified gaps, not yet built)

- Human-in-the-loop ticket confirmation (draft → confirm with the employee → create) and multi-ticket selection when a status check matches more than one ticket -- currently a ticket is filed or listed without an explicit confirm/select step.
- API error handling and retry logic for Jira/OpenAI outages.
- A persistence layer that scales past demo/single-machine use (see the checkpointer risk below) if this ever serves real concurrent traffic.

## Architecture

A single-process LangGraph state machine (`agent/graph.py`, `agent/nodes.py`), reachable from a Chainlit web UI, with a SQLite-backed checkpointer and a separate email-keyed long-term memory store. A multi-agent redesign (Intent Agent → Retrieval Agent → Ticket Agent behind a Supervisor) was evaluated and deliberately not pursued: it would add coordination and failure-boundary surface without addressing this design's actual open risk, which is cost and concurrency at scale, not the shape of the code. See [README.md](README.md) for a diagram and [architecture.drawio](architecture.drawio) for the editable version.

## Non-Goals

- Ticketing platforms other than Jira (no Asana, Notion, Linear, etc. in this version).
- A built-in analytics or usage-reporting dashboard.
- A native mobile front-end (the web chat UI is reachable from a mobile browser, but no dedicated app).

## Risks / Open Questions

- **Cost and scalability** — every question triggers at least one embedding call and one classification call, plus a re-ranker call and a groundedness-judge call if it clears the retrieval threshold (the re-ranker added a second LLM call to this path; see [README.md's Evidence section](README.md#evidence)); ticket creation adds a drafting call. The semantic cache only ever short-circuits this for a repeated escalation, never a repeated answer, so it does not reduce cost on the answer path. At KB sizes and query volumes materially larger than today's 410 entries and single-session testing, per-query OpenAI cost and latency should be measured before this is treated as production-ready.
- **The checkpointer is explicitly a demo-scale choice, not a production one** — LangGraph's own `SqliteSaver` docstring states it is "meant for lightweight, synchronous use cases (demos and small projects)" and serialises all access behind one lock, which is fine at the concurrency the Chainlit web UI sees in testing but would become a bottleneck under real concurrent multi-user load; a production deployment would need `AsyncSqliteSaver` or a `PostgresSaver` instead, a swap that does not change `agent/graph.py`'s public shape.
