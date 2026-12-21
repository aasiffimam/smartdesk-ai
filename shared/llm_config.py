"""Shared OpenAI client timeout and retry settings for per-turn LLM calls.

Without an explicit timeout, a stalled connection to the OpenAI API can
block a whole conversation turn for several minutes before the SDK's own
default gives up -- confirmed directly against this project's own agent: an
embedding call hung on a WinError 10060 connection timeout, with nothing in
the codebase bounding how long the retry loop was allowed to take. A short
timeout with one retry fails fast instead. Every ChatOpenAI and
OpenAIEmbeddings construction on the live, per-question path imports these
rather than each defining its own copy, since the value and its reasoning
are the same everywhere. ingestion.index_kb is the one exception: it embeds
the whole knowledge base in a single bulk, one-time call, which needs a
longer budget than an interactive turn, so it defines its own.
"""

REQUEST_TIMEOUT = 30
MAX_RETRIES = 2
