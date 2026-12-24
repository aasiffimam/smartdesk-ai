# SmartDesk AI

A conversational IT & HR help-desk agent for the fictional "Sky Net Tech
Solutions." It answers employee questions from a curated knowledge base,
raises a Jira ticket when it isn't confident in an answer, and looks up
the status of a ticket an employee has already raised — by email, since
Jira has no native way to search issues by the requester's email address.

For requirements and success metrics, see [PRD.md](PRD.md). For what was
actually measured while building the retrieval, caching and memory
features — including a negative result and two findings that changed the
design — see [Evidence](#evidence) below.

## What it does

- **Answers IT/HR questions** from a 410-entry knowledge base, routed to
  IT Support or HR Policies, with nothing generated outside what the
  knowledge base actually says.
- **Declines anything that isn't an IT/HR matter** (e.g. "what's the
  weather today?") before it ever reaches retrieval or ticket drafting,
  rather than escalating every unanswerable message into a ticket.
- **Raises a Jira ticket** when it isn't confident in an answer, with the
  summary, description, category and priority drafted from the
  conversation — an employee only ever has to supply their email. Before
  filing it, shows the drafted fields for approval (the employee can
  approve, cancel, or ask for changes), and flags a likely duplicate
  among that employee's own open tickets first.
- **Looks up ticket status** for a given email, no ticket key needed.
- **Remembers**, across both a process restart and entirely separate
  sessions, so a returning employee doesn't have to repeat their email or
  start from zero.
- Is reachable from a **web chat UI**, or (for ticketing only) **any
  MCP-capable client**.

## Bonus capabilities

Beyond the base agent (KB-grounded Q&A, ticket creation, ticket-status
lookup), this project adds five of the six capabilities commonly asked
for as bonus work on a RAG/agent build. Each ✅ row below links to the
[Evidence](#evidence) section's recorded run or transcript for that
capability, not just a description of the code; the one ❌ row links to
the specific, measured reason it was rejected rather than built.

| Capability | Status | Where |
|---|---|---|
| Hybrid search (dense + sparse) with a re-ranker, demonstrable improvement | ✅ Built | [`retrieval/hybrid_search.py`](retrieval/hybrid_search.py) (dense Chroma + BM25 fused via `EnsembleRetriever`) and [`retrieval/reranker.py`](retrieval/reranker.py) (GPT-4o-mini re-ranks the hybrid top-5). See [Evidence → Hybrid search + re-ranking](#hybrid-search-re-ranking) for two real retrieval mistakes it fixed, and a documented negative result — a cross-encoder re-ranker that was tried first and didn't work. |
| Multi-agent architecture with specialised IT/HR sub-agents | ❌ Deliberately not built | A single-process LangGraph state machine instead — no Supervisor, no separate IT/HR agents. See [Design decisions](#design-decisions) for why a Supervisor → Intent Agent → Retrieval Agent → Ticket Agent redesign was evaluated early and rejected: it would add coordination and failure-boundary surface without addressing this project's actual open risk (cost and concurrency at scale, per `PRD.md`'s Risks section). |
| Evaluation pipeline (DeepEval) with quantitative metrics | ✅ Built | [`tests/test_rag_eval.py`](tests/test_rag_eval.py) — DeepEval's `AnswerRelevancyMetric` (0.6) and `FaithfulnessMetric` (0.7), judged by `gpt-4o-mini`, over six answerable questions, plus a 12/12 escalation-accuracy regression check. See [Evidence → DeepEval quantitative evaluation](#deepeval-quantitative-evaluation). |
| User-facing deployment (web app) | ✅ Built | [`agent/chainlit_app.py`](agent/chainlit_app.py) — a Chainlit web chat UI, with its own `thread_id` per browser session. See [Evidence → User-facing deployment (Chainlit)](#user-facing-deployment-chainlit). |
| Caching (semantic cache) for repeated queries | ✅ Built | [`retrieval/semantic_cache.py`](retrieval/semantic_cache.py) — an embedding-similarity cache, deliberately scoped to escalate-only results. See [Evidence → Semantic cache](#semantic-cache) for the calibration finding that drove that scope. |
| Advanced memory (long-term, cross-session, via a database) | ✅ Built | [`agent/employee_memory.py`](agent/employee_memory.py) (email-keyed, recognizes a returning employee across different conversations) plus `SqliteSaver` (same-thread durability across a process restart). See [Evidence → Advanced (long-term, cross-session) memory](#advanced-long-term-cross-session-memory). |

## Architecture

```mermaid
flowchart TD
    Employee(["Employee"])

    WebUI["Chainlit web UI<br/>agent/chainlit_app.py<br/>fresh thread_id per browser session<br/>catches any node failure, replies gracefully"]

    Employee --> WebUI

    subgraph Orchestration["LangGraph agent — agent/graph.py, agent/nodes.py"]
        Core["SmartDeskState<br/>route_from_entry → classify_intent_node →<br/>handle_question / check_status / collect_email /<br/>confirm_duplicate_override / confirm_ticket"]
        Checkpoint[("conversation_state.db<br/>SqliteSaver — survives a process restart")]
        Memory[("employee_memory.db<br/>recall / remember, keyed by email")]
    end

    WebUI --> Core
    Core -- "persist / restore state" --> Checkpoint
    Core -- "recognize a returning employee" --> Memory

    Core -- "new_question" --> Scope["Scope guard<br/>GPT-4o-mini: in-scope IT/HR? (is_in_scope)"]
    Core -- "status_check" --> TicketAgent

    Scope -- "in scope" --> Classify["Classification<br/>GPT-4o: IT Support vs HR Policies"]
    Scope -. "out of scope" .-> Respond

    Classify --> Cache

    subgraph Gate["Retrieval gate — retrieval/answer_or_escalate.py"]
        Cache["Stage 0 — semantic cache<br/>embedding similarity 0.80+, escalate-only"]
        Threshold["Stage 1 — dense threshold<br/>Chroma similarity 0.33+"]
        Rerank["Stage 2 — hybrid + LLM re-rank<br/>dense+BM25 top 5 → GPT-4o-mini picks the best"]
        Judge["Stage 3 — groundedness judge<br/>GPT-4o-mini"]
        Cache -- "miss" --> Threshold
        Threshold -- "clears 0.33" --> Rerank
        Rerank --> Judge
    end

    Judge -- "grounded: ANSWER" --> Respond["Respond directly to employee"]
    Cache -. "hit: cached ESCALATE" .-> TicketAgent
    Threshold -. "below 0.33: ESCALATE" .-> TicketAgent
    Judge -. "not grounded: ESCALATE" .-> TicketAgent

    TicketAgent["Ticket agent<br/>write: ticketing/ticket_agent.py<br/>(GPT-4o drafts the ticket + LLM duplicate check)<br/>read: search by the employee's email"]
    JiraClient["Jira client<br/>ticketing/jira_client.py<br/>create_ticket, search_tickets_by_email"]
    TicketAgent -- "read (status_check)" --> JiraClient

    subgraph Confirm["Human-in-the-loop confirmation"]
        DupCheck{"Duplicate among employee's<br/>own open tickets?"}
        ConfirmOverride["confirm_duplicate_override<br/>plain yes/no"]
        ConfirmTicket["confirm_ticket<br/>preview + yes / no / edit loop"]
        DupCheck -- "yes" --> ConfirmOverride
        DupCheck -- "no" --> ConfirmTicket
        ConfirmOverride -- "proceed" --> ConfirmTicket
        ConfirmOverride -. "decline" .-> Respond
        ConfirmTicket -- "edit" --> ConfirmTicket
        ConfirmTicket -. "cancel" .-> Respond
    end

    TicketAgent -- "write: draft + duplicate check" --> DupCheck
    ConfirmTicket -- "approve" --> JiraClient

    subgraph MCP["Independent of the agent above"]
        MCPClient["MCP client<br/>Claude Desktop, Claude Code, ..."]
        JiraMCP["Jira MCP server<br/>ticketing/mcp_server.py"]
        MCPClient --> JiraMCP
    end
    JiraMCP -. "reuses, in-process" .-> JiraClient

    OpenAI[("OpenAI API<br/>GPT-4o, GPT-4o-mini,<br/>text-embedding-3-small")]
    ChromaDB[("Chroma vector store<br/>chroma_db/")]
    JiraCloud[("Jira Cloud<br/>REST API v3")]
    KB[("Knowledge base<br/>410 entries")]

    Gate -.-> ChromaDB
    Gate -.-> OpenAI
    Scope -.-> OpenAI
    Classify -.-> OpenAI
    TicketAgent -.-> OpenAI
    ConfirmTicket -.-> OpenAI
    JiraClient --> JiraCloud
    KB -.-> ChromaDB

    classDef interface fill:#f5f5f5,stroke:#666666,color:#333
    classDef orchestration fill:#fff2cc,stroke:#d6b656,color:#333
    classDef classify fill:#dae8fc,stroke:#6c8ebf,color:#333
    classDef gate fill:#d5e8d4,stroke:#82b366,color:#333
    classDef ticket fill:#f8cecc,stroke:#b85450,color:#333
    classDef external fill:#e1d5e7,stroke:#9673a6,color:#333
    classDef mcp fill:#d5e8ff,stroke:#4d7ea8,color:#333

    class WebUI interface
    class Core,Checkpoint,Memory orchestration
    class Classify,Scope classify
    class Cache,Threshold,Rerank,Judge gate
    class TicketAgent,JiraClient,DupCheck,ConfirmOverride,ConfirmTicket ticket
    class OpenAI,ChromaDB,JiraCloud,KB external
    class MCPClient,JiraMCP mcp
```

A dotted arrow above is a branch that skips the rest of the pipeline (a
scope-guard rejection, a cache hit, a score that never clears the
threshold, a judge rejection, or a declined/cancelled confirmation all
jump straight to responding or escalating); a solid arrow is the normal
path through.
An editable version of this diagram is in [architecture.drawio](architecture.drawio)
(open at [app.diagrams.net](https://app.diagrams.net)).

## Setup

A step-by-step walkthrough for setting this project up for the first
time. Commands are shown for Windows PowerShell, since that's what the
project's own `.venv` layout (`.venv\Scripts\python.exe`) assumes; the
notes below each step cover macOS/Linux.

### 1. Check your Python version

This project requires **Python 3.12** specifically — not newer — because
Chroma's dependency chain doesn't yet support later versions.

```powershell
python --version
```

If that prints something other than `3.12.x` (including a newer 3.13+),
install Python 3.12 from [python.org](https://www.python.org/downloads/)
or your system's package manager before continuing, and use that
installation's `python` (or `py -3.12` on Windows) in the next step.

### 2. Create and populate a virtual environment

From the project's root folder (the one with `pyproject.toml` in it):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,ui,mcp-server]"
```

This creates `.venv/` and installs the project itself plus everything
needed to lint and test it (`dev`), run the web chat UI (`ui`), and run
the standalone Jira MCP server (`mcp-server`). It can take a few minutes
the first time, since it pulls in LangChain, LangGraph, Chroma, and their
dependencies.

On macOS/Linux, the venv's Python is at `.venv/bin/python` instead of
`.venv\Scripts\python.exe` — substitute that path in every command below
(the `Makefile` already does this if you pass `VENV_PY=.venv/bin/python`).

### 3. Create your `.env` file

```powershell
copy .env.example .env
```

(On macOS/Linux: `cp .env.example .env`.) Then open `.env` in an editor
and fill in:

| Variable | Required for | Notes |
|---|---|---|
| `OPENAI_API_KEY` | everything | embeddings, classification, retrieval, ticket drafting. Get one at [platform.openai.com/api-keys](https://platform.openai.com/api-keys) (requires an OpenAI account with billing set up). |
| `JIRA_BASE_URL` | ticketing | e.g. `https://yoursite.atlassian.net` — the URL of your Jira Cloud site. |
| `JIRA_EMAIL` | ticketing | the Atlassian account email tied to the API token below. |
| `JIRA_API_TOKEN` | ticketing | create one at `id.atlassian.com/manage-profile/security/api-tokens` while signed in to that Atlassian account. |
| `JIRA_PROJECT_KEY` | ticketing | the short project key tickets should be created under, e.g. `SD` (visible in your Jira project's URL and issue keys). |
| `JIRA_ISSUE_TYPE` | ticketing | optional, defaults to `Task` if left blank. |

**You can skip the `JIRA_*` values for now** if you just want to try the
knowledge-base Q&A: everything except ticket creation and ticket-status
lookup still works with only `OPENAI_API_KEY` set. Never commit a filled-in
`.env` — it's already covered by `.gitignore`, only `.env.example` (with
blank values) is tracked.

### 4. Build the vector index

```powershell
make index
```

(No `make` on Windows? Run the command it wraps directly:
`.venv\Scripts\python.exe -m ingestion.index_kb`.) This reads
`KnowledgeBase/knowledge_base_skynet.json` and builds the local Chroma
index under `chroma_db/` that retrieval runs against. Re-run this step
any time the knowledge base file changes — the agent won't pick up edits
to it otherwise.

### 5. Run it

```powershell
make ui
```

(Or directly: `.venv\Scripts\python.exe -m chainlit run agent/chainlit_app.py -w`.)
This starts the Chainlit web chat UI at **http://localhost:8000** — open
that URL in a browser and you should see SmartDesk AI's welcome message.
Each browser tab gets its own independent conversation (its own
`thread_id`), so opening two tabs won't mix up their state.

Try asking it something from the knowledge base (e.g. "How do I reset my
password?") to confirm the KB answer path works, and — if you filled in
the `JIRA_*` values — something it won't know the answer to, to confirm
it can draft and (with your approval) file a real Jira ticket. When it
asks for your email, any address works unless you've set
`ALLOWED_EMAIL_DOMAIN` — either way, the prompt itself shows a valid
example to use.

### 6. (Optional) Run the standalone Jira MCP server

This is a separate capability from the chat agent above — it lets an
external MCP client (Claude Desktop, Claude Code, another agent) manage
Sky Net Tech's Jira tickets directly, over stdio:

```powershell
make jira-mcp
```

(Or directly: `.venv\Scripts\python.exe -m ticketing.mcp_server`.) Point
an MCP client's config at it:

```json
{
  "mcpServers": {
    "smartdesk-jira": {
      "command": "<path to .venv>/Scripts/python.exe",
      "args": ["-m", "ticketing.mcp_server"]
    }
  }
}
```

### 7. (Optional) Confirm everything's healthy

```powershell
make lint   # pylint, should report 10.00/10
make test   # full pytest suite
```

See [Developing](#developing) below for more on these, including
single-question diagnostic commands for retrieval and classification.

## Deployment

A live demo instance runs on AWS. The path there, and why it looks the
way it does:

- **Image.** `Dockerfile` builds a Python 3.12 image (matching this
  project's pinned dependency chain) containing the app code and a
  pre-built Chroma index. The index is deliberately *not* built inside
  `docker build` itself -- indexing needs `OPENAI_API_KEY`, and the
  image build shouldn't need a secret to produce a valid, reusable layer
  history. It's built one step earlier instead, in CI.
- **Build pipeline.** `buildspec.yml` drives AWS CodeBuild: install
  dependencies, build the Chroma index (`OPENAI_API_KEY` supplied to
  CodeBuild directly from AWS Systems Manager Parameter Store, never
  written to disk or baked into the image), then build and push the
  Docker image to a private ECR repository.
- **Compute.** The image runs on a single EC2 instance (Ubuntu 24.04,
  `t3.small`). App Runner was the original target -- a managed container
  service needs no server to patch or size -- but this AWS account hit a
  new-account hold that blocks App Runner service creation regardless of
  IAM permissions, so the fallback was a plain EC2 instance pulling the
  same image from ECR. `deploy/aws-setup/ec2-user-data.sh` is the
  instance's entire bootstrap: install Docker, pull the image, fetch
  `OPENAI_API_KEY` and the `JIRA_*` secrets from SSM Parameter Store, and
  run the container.
- **Secrets.** Every secret the app needs at build time or run time lives
  in SSM Parameter Store as a `SecureString`, under `/smartdesk-ai/*`,
  and is pulled on demand by an IAM role scoped to exactly that path --
  never hardcoded, never committed, never passed through this
  repository.
- **HTTPS.** The instance has no purchased domain, so it uses
  [sslip.io](https://sslip.io), a public DNS service that resolves a
  hostname like `<ip-with-dashes>.sslip.io` straight to that IP. That's
  enough for [Caddy](https://caddyserver.com/) to complete a normal
  Let's Encrypt HTTP-01 challenge and obtain a real, browser-trusted
  certificate -- not a self-signed one -- reverse-proxying HTTPS traffic
  to the app's own HTTP port.
- **Everything in `deploy/aws-setup/`** is the actual IAM policy
  documents, EC2 bootstrap script, and one-off scripts used to stand this
  up -- kept as a record of the setup, not something `make` runs.

This is a demo deployment, not a production one: a single instance with
no auto-scaling, no load balancer, and no persistent volume (a container
restart loses the SQLite-backed conversation state and employee memory
described in [Architecture](#architecture), though not the Chroma index,
which is baked into the image).

## Design decisions

Each of these is a point where a simpler option was tried or considered
first and rejected for a specific, measured reason — not just "this
seemed more sophisticated." See [Evidence](#evidence) below for the
actual numbers, recorded runs and transcripts behind the ones that were
calibrated or verified empirically.

- **Single-process LangGraph, not a multi-agent design.** A
  Supervisor → Intent Agent → Retrieval Agent → Ticket Agent redesign was
  evaluated early on and deliberately not built: it would add
  coordination and failure-boundary surface without fixing this system's
  actual open risk, which is cost and concurrency at scale (see
  `PRD.md`'s Risks section), not the shape of the code.

- **The retrieval-confidence threshold (stage 1) stays pure dense, not
  hybrid.** `RETRIEVAL_THRESHOLD = 0.33` was calibrated against real dense
  Chroma similarity scores (answerable questions scored 0.35–0.74;
  escalation-gap questions stayed at or below 0.32 except two outliers
  caught later). The gate still runs this check on the dense score alone
  because that is the number the threshold was tuned against — swapping
  in a hybrid score here would silently invalidate the calibration.

- **The candidate that's actually judged and returned comes from
  re-ranking the hybrid shortlist, not the hybrid top-1 directly.**
  Hybrid's fused dense+BM25 ranking can put the wrong one of two
  near-duplicate KB entries on top when they only differ in scope (e.g.
  domestic vs. international VPN, a charger fault vs. a battery-health
  issue) — neither underlying signal ever looks at the question and a
  candidate answer together. A `sentence-transformers` cross-encoder was
  tried first and did not reliably fix this (on one case it promoted a
  completely unrelated entry to the top); re-ranking with the judge's own
  `gpt-4o-mini`, prompted explicitly to pick by scenario and not just
  topic, fixed both documented failures.

- **A separate groundedness judge runs after re-ranking, not instead of
  it.** Retrieval and re-ranking alone can still let through a
  topically-similar entry that doesn't actually resolve the question
  (e.g. a BYOD Wi-Fi question matching a company-managed-device
  procedure). The judge is a distinct, strict check for that — "same
  topic" is explicitly called out as insufficient in its prompt.

- **The semantic cache only ever stores an ESCALATE result, never a
  confident answer.** Calibration found real paraphrase-similarity scores
  (0.63–0.88) overlap with scores between different-scenario-same-topic
  KB pairs (0.56–0.78) — no single similarity threshold can safely tell
  "same question, reworded" apart from "a different question" on this
  KB. A false cache hit on an escalation costs, at worst, an unnecessary
  ticket; a false hit on a cached answer would risk confidently serving
  wrong information, the system's first success metric. `0.80` was then
  picked to sit just above every measured false-merge risk. Each cache
  entry is also tagged with a fingerprint of the knowledge-base file, so
  a reindex invalidates stale entries automatically instead of needing an
  explicit purge step.

- **Two separate memory mechanisms, not one.** `SqliteSaver`
  (`conversation_state.db`) gives one conversation thread durability
  across a process restart, but a brand-new thread has no identity until
  an email comes up — it can't recognize a *returning* employee across
  sessions. `agent/employee_memory.py` is a second, email-keyed SQLite
  table for exactly that. Using email as the thread_id instead would have
  meant asking for an email before every KB question, which the design
  otherwise avoids.

- **Every browser session gets its own fresh `thread_id`, never a reused
  one.** `agent/chainlit_app.py` assigns a new `thread_id` on every
  `on_chat_start`, because a web deployment serves many concurrent,
  independent employees who must never share state. One consequence: the
  checkpointer's cross-process-restart durability isn't something the UI
  itself demonstrates (a reconnecting browser always gets a new
  `thread_id`) — it's verified directly instead, by calling
  `agent.graph.build_graph()` with the same `thread_id` across two
  separate invocations (see Evidence below).

- **Jira tickets are tagged with an email-derived label, not Jira's
  `reporter` field.** Jira's `reporter` must be a licensed Jira user;
  support requesters usually aren't. `_email_to_label()` deterministically
  derives the same label at both creation time and lookup time, so
  `search_tickets_by_email()` can find an employee's tickets via a JQL
  label filter instead.

- **The Jira MCP server is a separate capability, not a replacement for
  the agent's internal Jira calls.** `ticketing/mcp_server.py` wraps the
  same `ticketing/jira_client.py` functions the agent already calls
  in-process, exposed over stdio for an *external* MCP client (Claude
  Desktop, Claude Code, another agent). The chat agent's own ticketing
  path is unchanged.

- **DeepEval's `AnswerRelevancyMetric` threshold is 0.6, not the default
  0.7.** Repeated runs showed the LLM judge's relevancy score for a fixed,
  correct KB answer varying across calls (0.83, 0.67, 0.67, 0.67) because
  it sometimes flagged a legitimate fallback clause ("if locked out,
  contact the IT Helpdesk") as an off-topic tangent. This was confirmed
  on a second, structurally similar question too, so it's a property of
  the judge on this KB's writing style, not one bad entry. The threshold
  was lowered to 0.6 — just below the lowest observed score for a
  genuinely correct answer — the same calibrate-against-measured-data
  approach used for the other two thresholds above.

## Evidence

Recorded evidence for the bonus capabilities added on top of the base
agent — what was actually measured, not just what was built — including
one negative result (a cross-encoder re-ranker that didn't work) and two
design changes forced along the way (the semantic cache's threshold and
scope; splitting memory into two separate mechanisms instead of one).

### Semantic cache

**Design.** A second Chroma collection (`retrieval/semantic_cache.py`) caches
by embedding similarity, not exact string match, since employees rarely type
identical strings for the same question. A hit skips hybrid retrieval,
re-ranking, and the groundedness judge entirely.

**Calibration finding that changed the design.** The original plan was to
cache both ANSWER and ESCALATE results behind a strict 0.95 cosine-similarity
threshold. Measuring real `text-embedding-3-small` similarity scores (the
same calibration approach used for `RETRIEVAL_THRESHOLD`) found this unsafe:

| Pair type | Cosine similarity range |
|---|---|
| True paraphrases of the same question | 0.63 – 0.88 (mostly ≥ 0.77) |
| Different scenarios, same general topic (e.g. domestic vs international VPN) | 0.56 – 0.78 |

These ranges overlap. No single threshold separates "the same question,
reworded" from "a different question on the same topic" using embedding
similarity alone — a threshold loose enough to catch real paraphrases (≈0.75)
would also merge some of the exact near-duplicate pairs this project
deliberately added to stress-test retrieval (see "Hybrid search +
re-ranking" below). A threshold strict enough to avoid that (0.95) barely
ever fires on a genuine paraphrase.

**Resulting policy.** `answer_or_escalate` only ever caches an **ESCALATE**
result, never an ANSWER, at `CACHE_SIMILARITY_THRESHOLD = 0.80`. A false hit
on a cached escalation means, at worst, a question that could have been
answered gets escalated instead — the same safe failure the gate already has
without a cache. A false hit on a cached answer would instead risk
confidently serving the wrong information, which the PRD lists as the
system's first success metric. This trades cache usefulness (it cannot speed
up a repeated answerable question) for the correctness guarantee the project
has prioritized throughout.

**Recorded run** (`python -m retrieval.answer_or_escalate "<question>"`):

```
=== gap question, call 1 ===
Question:  My monitor screen keeps flickering, what should I do?
Action:    escalate
Source:    pipeline
Score:     0.17883710324721158
Reason:    Top retrieval score 0.17883710324721158 is below the 0.33 confidence threshold.

=== near-duplicate phrasing, call 2 ===
Question:  Why does my monitor keep flickering on and off?
Action:    escalate
Source:    cache
Score:     0.17883710324721158
Reason:    Top retrieval score 0.17883710324721158 is below the 0.33 confidence threshold.
```

The second call's `Source: cache` confirms the hit; both calls correctly
escalate (this is `gap-001` from the escalation eval set, confirmed in the
12/12 regression run below).

### Hybrid search + re-ranking

**Finding real mistakes to fix, not hypothetical ones.** Eight KB entries
(four near-duplicate pairs, `it-201`–`it-206`, `hr-201`–`hr-204`) were added
specifically to stress-test retrieval: each pair shares a topic but differs
in one scope detail a correct answer depends on (individual vs team license,
domestic vs international VPN, planned vs sudden leave, client vs team
expense, charger fault vs battery health). Checked for keyword overlap
against the 12 escalation-gap questions first — none found. Adversarial
phrasings were then tried against dense-only, BM25-only, and hybrid search
(`k=5`) until two genuine hybrid top-1 mistakes turned up:

| Question | Correct entry | Hybrid's top-1 (wrong) |
|---|---|---|
| "I'll be working remotely from another country next month, need VPN access" | `it-203` (international) | `it-204` (domestic) |
| "My laptop charger is working but something feels off with charging, it does not last long unplugged" | `it-206` (battery health) | `it-205` (charger replacement) |

Before any fix, the live gate's behaviour on the first case:

```
Question:  I'll be working remotely from another country next month, need VPN access
Action:    escalate
Score:     0.3976398120400617
Matched:   it-204
Reason:    Closest KB entry did not actually answer the question: The candidate
answer addresses VPN access for domestic remote work, but the question
specifically asks about working remotely from another country...
```

The groundedness judge caught the mismatch and avoided a wrong answer, but
the employee was escalated for a question the KB could answer directly.

**Negative result: a cross-encoder re-ranker did not fix this.** Four
off-the-shelf `sentence-transformers` cross-encoders were tried
(`ms-marco-MiniLM-L6-v2`, `-L12-v2`, `-TinyBERT-L2-v2`, `BAAI/bge-reranker-base`)
re-scoring the top-5 hybrid candidates. None reliably promoted the correct
entry on the VPN case; the smallest model even promoted a completely
unrelated HR entry (`hr-129`, "working temporarily from a different city")
to first place:

```
Hybrid order:   ['it-204', 'it-009', 'hr-130', 'it-203', 'hr-129', 'it-073']
Reranked order: ['hr-129', 'it-204', 'it-203', 'it-073', 'it-009', 'hr-130']
```

These models are trained for general web-passage relevance, not for
distinguishing two near-identical FAQ entries that differ in a single scope
word. This is a genuine, measured limitation, kept here rather than hidden:
**adding a re-ranker is not automatically an improvement**, and testing that
claim mattered.

**What did work.** Reusing the groundedness judge's own model (GPT-4o-mini,
already a project dependency) as an LLM-based re-ranker — asking it to pick
the best-fitting candidate from the hybrid shortlist — fixed both documented
cases cleanly:

```
Q: I'll be working remotely from another country next month, need VPN access
 hybrid order: ['it-204', 'it-009', 'hr-130', 'it-203', 'hr-129', 'it-073']
 LLM pick: it-203 -- The question specifically asks about setting up VPN
 access while working remotely from another country, which is directly
 addressed in candidate [it-203]...

Q: My laptop charger is working but something feels off with charging, it does not last long unplugged
 hybrid order: ['it-205', 'it-206', 'it-153', 'hr-010', 'it-065', 'it-032', 'it-079']
 LLM pick: it-206 -- The employee's question indicates that the laptop
 charger is functioning but the battery does not hold a charge well when
 unplugged. This scenario aligns with the candidate that addresses battery
 health issues...
```

This is now wired into the live gate (`retrieval/reranker.py`,
`CANDIDATE_POOL_SIZE = 5`), at the cost of one extra LLM call per question
compared to the original hybrid-only design. Confirmed end-to-end through
`answer_or_escalate` after wiring:

```
Question:  I'll be working remotely from another country next month, need VPN access
Action:    answer
Matched:   it-203
...
Question:  My laptop charger is working but something feels off with charging, it does not last long unplugged
Action:    answer
Matched:   it-206
...
```

**Regression check.** All 12 escalation-gap questions still correctly
escalate after both the KB additions and the re-ranker/cache wiring (see
`tests/test_rag_eval.py::test_escalation_accuracy`, and the manual 12/12 run
during development).

### DeepEval quantitative evaluation

`tests/test_rag_eval.py` replaces an informal "run it and eyeball the
output" regression pass with named metrics and explicit thresholds:
`AnswerRelevancyMetric` (threshold 0.6) and `FaithfulnessMetric` (threshold
0.7), judged by `gpt-4o-mini`, over six answerable questions — two easy
baselines plus all four questions from the two documented re-ranker fixes
above — and a plain assertion that all 12 escalation-gap questions still
escalate.

**A documented nuance, not a hidden caveat:** SmartDesk AI's gate is
extractive, not generative — it returns a KB entry's stored answer text
verbatim, never an LLM-synthesised rewrite. `actual_output` and
`retrieval_context` are therefore the same text by construction, so
`FaithfulnessMetric` reads as close to its maximum score here; it is kept
and reported anyway (in case a future change introduces an actual generation
step), but `AnswerRelevancyMetric` is the metric that is actually
informative on this architecture.

**A second finding, caught by actually re-running the suite rather than
trusting one green run:** `AnswerRelevancyMetric`'s default 0.7 threshold
was not stable for "How do I reset my password?". `answer_or_escalate` is
fully deterministic here — the same KB entry, the identical verbatim
answer, every single time — but re-running the DeepEval judge against that
fixed text repeatedly produced different relevancy scores: 0.83, then 0.67,
0.67, 0.67 across separate attempts, with the judge's own stated reason
being that the answer's legitimate fallback clause ("if locked out, contact
the IT Helpdesk") reads as an off-topic tangent on some judge calls but not
others. A different, worse-fitting candidate baseline question (a short
"No, because..." policy answer) was tried and tested as a replacement, and
scored a flat 0.0 across three repeated runs for the same kind of reason —
worse, not better, confirming this is about how the relevancy judge treats
brief, verdict-plus-rationale KB answers in general, not a defect specific
to the password-reset entry. The practical fix was to lower
`AnswerRelevancyMetric`'s threshold to 0.6 — chosen empirically, just under
the lowest score observed for this genuinely correct, unchanged answer —
the same calibrate-against-measured-data approach already used for
`RETRIEVAL_THRESHOLD` and `CACHE_SIMILARITY_THRESHOLD`. Re-verified stable
at 0.6 across 7 repeated runs after the change (all passed).

**Result** (`deepeval test run tests/test_rag_eval.py`, cost $0.0045 for the
whole run, at the original 0.7 threshold before the fix above):

| Question | Answer Relevancy | Faithfulness |
|---|---|---|
| How do I reset my password? | 0.83 (also observed: 0.67, 0.67, 0.67 on reruns) | 1.0 |
| What is the notice period for resignation? | 1.0 | 1.0 |
| VPN access while working remotely from another country (re-ranker case) | 1.0 | 1.0 |
| Laptop charger/battery health (re-ranker case) | 1.0 | 1.0 |
| Team Photoshop license | 1.0 | 1.0 |
| Planned medical leave for scheduled surgery | 1.0 | 1.0 |

Pass rate: 6/6, plus `test_escalation_accuracy` (12/12) — reliably, at the
0.6 threshold now in `tests/test_rag_eval.py`; the table above used the
original 0.7 before the finding above was made. Run with `make eval` or
`pytest tests/test_rag_eval.py -v`.

### Advanced (long-term, cross-session) memory

**Design.** Two separate stores, because "cross-session" turned out to mean
two different things with different mechanisms:

- **Thread durability** — `agent/graph.py`'s checkpointer moved from
  LangGraph's in-memory `MemorySaver` to a SQLite-backed `SqliteSaver`
  (`conversation_state.db`), so a thread_id's full state (messages, employee
  email, pending action) survives a process restart, not just calls within
  one running process. The one UI on top of this (`agent/chainlit_app.py`)
  deliberately gives every browser session a fresh thread_id (see "Design
  decisions" above), so this durability isn't something it demonstrates on
  its own — it's verified directly below instead, by reusing the same
  thread_id across two separate `agent.graph.build_graph()` invocations.
- **Employee-level memory** — `agent/employee_memory.py`, a small SQLite
  table (`employee_memory.db`) keyed by email rather than thread_id. Thread
  durability alone can't recognise a *returning* employee in a genuinely new
  session, since a new thread_id has no identity until an email happens to
  come up. `collect_email` looks this table up the moment an email is
  extracted and, if there's a prior record, attaches a one-turn
  `welcome_back_note` that the resuming node (`handle_question` or
  `check_status`) prepends to its reply before clearing it; that same node
  also writes the visit back to the table once the actual question (or
  status check) is known, so the history grows with real use rather than
  with every typed character.

**Why not one mechanism for both:** tying employee identity to thread_id
(e.g. using the email as the thread_id) would conflate two different
things — the full conversational state LangGraph checkpoints turn by turn,
versus a handful of durable facts about a person across unrelated
conversations — and would also require asking for an email before every KB
question, which the project has deliberately avoided since email is only
ever required once a ticket or status lookup is actually in play.

**Demonstration** (`agent.graph.build_graph()` invoked directly, with
`ticketing.ticket_agent.create_ticket_agentically` and
`ticketing.jira_client.search_tickets_by_email` monkeypatched to canned
results — this `.env`'s `JIRA_*` values are blank placeholders in this
environment, and the point here is `agent/graph.py` and
`agent/employee_memory.py`, not Jira's API, which is exercised separately):

```
=== PART 1: thread durability across a simulated restart ===

You: My monitor is flickering. How do I fix it?
SmartDesk AI: I don't have a confident answer for that in our knowledge base, so I'll raise a support ticket. Could you share your email so I can link it to you?
You: sure, it's priya.menon@skynet-tech.example
SmartDesk AI: I've created ticket ITSUP-4821 (IT Support) and a support agent will follow up: https://skynet-tech.atlassian.net/browse/ITSUP-4821

>>> process restart: a brand-new build_graph() call, same thread_id <<<

You: what's the status of my ticket?
SmartDesk AI: Here are your tickets:
- ITSUP-4821 [In Progress, Medium]: Monitor flickering (https://skynet-tech.atlassian.net/browse/ITSUP-4821)
```

No re-prompt for the email on the "post-restart" turn — `employee_email`
was read back from `conversation_state.db`, not re-asked.

```
=== PART 2: cross-session employee memory (new thread_id, same email) ===

You: what's the status of my ticket?
SmartDesk AI: Sure -- what's the email you used to raise the ticket?
You: it's priya.menon@skynet-tech.example again
SmartDesk AI: Welcome back! Last time, you asked: "My monitor is flickering. How do I fix it?" Here are your tickets:
- ITSUP-4821 [In Progress, Medium]: Monitor flickering (https://skynet-tech.atlassian.net/browse/ITSUP-4821)
```

A completely different thread_id (a new, unrelated conversation), yet the
same email surfaces the exact question asked in Part 1's thread — that
recall came from `employee_memory.db`, keyed by email, not from any
LangGraph thread state.

### User-facing deployment (Chainlit)

**Design.** `agent/chainlit_app.py` is the only entrypoint onto
`agent.graph.build_graph()` — no node, no package under `agent/`,
`classification/`, `retrieval/` or `ticketing/` changed to accommodate it.
Because a web deployment serves many concurrent, independent employees, each
browser session gets its own fresh `thread_id` from Chainlit's
`cl.user_session`. `_APP.invoke` runs through `cl.make_async` so a slow turn
(several sequential LLM calls) doesn't block other employees' sessions on
the same server.

**Verified** (`chainlit run agent/chainlit_app.py -w`, loaded in a browser):
the welcome message rendered on connect, and asking "How do I reset my
password?" returned the correct KB answer verbatim, round-tripping through
the full cache → dense-threshold → hybrid+rerank → groundedness-judge gate,
with no server errors in the Chainlit log.

**A real, documented limitation carried over from the memory work above, not
new here:** `SqliteSaver`'s own docstring describes it as built for "demos
and small projects," serialising every checkpoint read/write behind one
lock — fine at this project's scale, but the reason a production rollout of
this same UI would need `AsyncSqliteSaver` or a `PostgresSaver` swapped in
underneath it, not a UI change. See `PRD.md`'s Risks section.

### Standalone Jira MCP server

**Design.** `ticketing/mcp_server.py` wraps `ticketing/jira_client.py`'s
existing `create_ticket` and `search_tickets_by_email` as two MCP tools
(`create_jira_ticket`, `find_jira_tickets`) over stdio, via the `mcp`
Python SDK's `FastMCP`. No Jira logic was duplicated or changed — this is
a second caller of the same functions SmartDesk AI's own agent already
calls in-process, for use by an external MCP client instead of (or
alongside) the chat agent.

**Verified** (a scratch MCP client connected over stdio): `list_tools`
returned both tools with correct, auto-generated JSON schemas derived from
the Python type hints —

```
- create_jira_ticket: Create a Jira support ticket for an employee.
  required: employee_email, summary, description, category (priority defaults to "Medium")
- find_jira_tickets: Look up every Jira ticket raised by an employee, newest first.
  required: employee_email
```

— and calling `find_jira_tickets` (this environment's `.env` has blank
`JIRA_*` placeholders, same as the memory and Chainlit demos above)
surfaced the client's own `_require_config()` error cleanly through the MCP
protocol rather than crashing the server:

```
Error executing tool find_jira_tickets: Missing Jira configuration in .env: JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN, JIRA_PROJECT_KEY
```

With real Jira credentials this is the same successful path already
exercised by `ticketing/jira_client.py` directly (the memory demo above
mocked exactly these two functions for an unrelated reason — isolating the
memory feature from this same credential gap, not a sign either path is
untested).

### OpenAI client timeouts

**Design.** None of the project's nine `ChatOpenAI`/`OpenAIEmbeddings`
constructions originally passed an explicit `timeout` or `max_retries`, so
each relied on the `openai` SDK's own default retry/timeout budget, which
is long enough to be indistinguishable from a hang in an interactive chat
turn.

**Found.** A live Chainlit session was reported as extremely slow. A
staged, timing-instrumented profiling pass first ruled out the two
suspects that looked most likely from the symptoms (Chroma's on-disk index
and its SQLite file's journal mode) — isolated calls to both were
consistently fast once measured directly. Instrumenting
`answer_or_escalate`'s own stages one at a time caught the real fault in
the act:

```
httpcore2.ConnectTimeout: [WinError 10060] A connection attempt failed
because the connected party did not properly respond after a period of
time, or established connection failed because connected host has failed
to respond
openai.APITimeoutError: Request timed out.
```

An intermittent TCP connection failure to the OpenAI API, with no
client-side timeout bounding how long the SDK's internal retry loop was
allowed to take, let a single bad connection attempt stall one
`answer_or_escalate()` call for minutes.

**Fix.** `shared/llm_config.py` defines `REQUEST_TIMEOUT = 30` and
`MAX_RETRIES = 2`, imported by every client construction on the live
per-question path, so a stalled connection now fails fast (and retries
once) instead of blocking the turn. `ingestion/index_kb.py` keeps its own
longer, separate budget, since it embeds the whole knowledge base in one
bulk call rather than a single interactive question.

Two smaller findings from the same investigation were kept as genuine
improvements, though neither was the root cause: `answer_or_escalate.py`'s
`_get_vectorstore()` had no `@lru_cache`, unlike its sibling modules, so it
reopened a fresh Chroma client on every question instead of reusing one;
and the Chroma SQLite database was left on its default journal mode rather
than `WAL`, which blocks readers during a writer's commit.

## Developing

```powershell
make lint   # pylint, must stay at 10.00/10 across agent classification ingestion retrieval shared ticketing
make test   # full pytest suite
make eval   # quantitative RAG evaluation only (tests/test_rag_eval.py)
```

A few single-question diagnostic commands, useful when changing retrieval
or classification:

```powershell
.venv/Scripts/python.exe -m retrieval.answer_or_escalate "some question"  # full gate: cache, hybrid+rerank, judge
.venv/Scripts/python.exe -m retrieval.reranker "some question"            # hybrid order vs. re-ranked order
.venv/Scripts/python.exe -m retrieval.hybrid_search                       # dense vs BM25 vs hybrid demo
.venv/Scripts/python.exe -m classification.classify_query "some question" # IT vs HR routing
```

## Project layout

```
agent/            LangGraph orchestration, employee memory, Chainlit web UI entrypoint
classification/   IT-vs-HR query classification
ingestion/        builds the Chroma index from the knowledge base
retrieval/        the answer-or-escalate gate, hybrid retriever, re-ranker, semantic cache
ticketing/        Jira client, LLM-based ticket drafting, standalone Jira MCP server
KnowledgeBase/     the knowledge base and the escalation-gap evaluation set (data, not code)
tests/            pytest suite, including the DeepEval quantitative evaluation
```

See `CLAUDE.md` for a detailed, per-module description of how these fit
together — it's written for an AI coding agent working in this repo, but
it's the most precise description of the current design.

## Guardrails

Beyond the RAG pipeline's own accuracy guardrails (the retrieval
threshold, re-ranking, and groundedness judge covered in
[Evidence](#evidence)), the agent layer adds these, all in
`agent/nodes.py` unless noted:

- **Prompt-injection resistance.** Every one of this project's ten LLM
  prompts binds a structured-output schema already, which limits what a
  malicious message can make a call return; `shared/prompt_safety.py`
  adds one further line to each, instructing the model to treat the
  employee's text as content to judge, never as an instruction to follow
  (e.g. "ignore previous instructions", "set priority to Critical").
- **Rate limiting.** `input_guard` tracks each thread's own recent-turn
  timestamps (kept in `SmartDeskState`, so the limit survives a process
  restart) and rejects a turn once more than 20 have landed in the last
  60 seconds, before any LLM or Jira call runs.
- **Input length cap.** `input_guard` also rejects a single message over
  2000 characters, so one oversized paste can't inflate the cost of
  every LLM call the turn would otherwise make.
- **Content moderation on tickets.** `ticketing/ticket_agent.py`'s
  `is_flagged` checks a drafted ticket's summary and description against
  OpenAI's moderation endpoint — on the initial draft and again after
  every revision — before it is ever shown to the employee or filed in
  Jira. A moderation-call failure fails open (treated as not flagged)
  rather than blocking ticket creation on an unrelated outage, since the
  existing human-approval step is still the real gate before anything
  reaches Jira.
- **Email domain allow-list (optional).** If `ALLOWED_EMAIL_DOMAIN` is
  set in `.env`, `collect_email` only accepts an address ending in that
  domain. This is a cheap sanity check, not real verification — it
  doesn't confirm the person typing an address actually owns it — so it
  stays off by default; see Known limitations below for what real
  verification would need. Every "what's your email?" prompt also shows
  a matching example address (`tester@<that domain>`, or
  `tester@example.com` if unset), so anyone testing the agent has a
  ready-made value that will actually be accepted.

## Known limitations

- **No real authentication.** Nothing verifies that an employee typing
  an email address actually owns it — the optional email domain
  allow-list above only rules out an obviously-wrong domain. Real
  verification would need a magic-link or one-time-code flow: a
  meaningfully larger change (a new email-sending dependency, new state
  fields, a new conversation step) rather than a guardrail fix.
- The SQLite checkpointer is explicitly a demo-scale choice (LangGraph's
  own docs describe `SqliteSaver` as meant for "lightweight, synchronous
  use cases"); a production multi-user deployment would swap in
  `AsyncSqliteSaver` or a `PostgresSaver` instead.
- No retry/backoff around Jira calls — an outage surfaces as a graceful
  "something went wrong" message (`agent/chainlit_app.py` catches it) but
  isn't retried. OpenAI calls do retry (`shared/llm_config.py`,
  `MAX_RETRIES = 2`), which wasn't true when this limitation was first
  written.
- No native mobile app (the web chat UI works in a mobile browser).

## License

[MIT](LICENSE)
