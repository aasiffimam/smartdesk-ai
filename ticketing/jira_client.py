"""Creates Jira support tickets for questions SmartDesk AI cannot answer.

This covers both the "write operation" and the "read operation" from the
SmartDesk AI brief:
  - create_ticket() files a Jira issue carrying the fields the brief
    requires: the employee's email, a one-line summary, a detailed
    description, a category, and a priority. It only builds and sends the
    Jira request; inferring those fields from the conversation is the job
    of ticketing.ticket_agent, which calls create_ticket() with the fields
    already filled in.
  - search_tickets_by_email() looks up the tickets a given employee has
    raised, so the agent can answer "what's the status of my ticket?"
    without the employee needing to know a ticket key. Jira has no native
    "reporter email" field for this (reporters are licensed Jira users,
    and support requesters usually are not), so each ticket is tagged with
    a label derived from the employee's email at creation time, and that
    same label is searched on at lookup time.

Requires these environment variables (see .env.example):
    JIRA_BASE_URL     e.g. https://yoursite.atlassian.net
    JIRA_EMAIL        the Atlassian account email tied to the API token
    JIRA_API_TOKEN    from id.atlassian.com/manage-profile/security/api-tokens
    JIRA_PROJECT_KEY  e.g. SD
    JIRA_ISSUE_TYPE   optional, defaults to "Task"

Usage:
    python -m ticketing.jira_client "employee@example.com" \
        "Unable to connect to VPN from home" \
        "VPN has been failing to connect since this morning." \
        "IT Support" "High"
"""

import os
import re
import sys
from dataclasses import dataclass

import requests
from dotenv import load_dotenv

# Load JIRA_* and OPENAI_API_KEY from the local .env file.
load_dotenv()

JIRA_BASE_URL = os.getenv("JIRA_BASE_URL", "").rstrip("/")
JIRA_EMAIL = os.getenv("JIRA_EMAIL", "")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN", "")
JIRA_PROJECT_KEY = os.getenv("JIRA_PROJECT_KEY", "")
JIRA_ISSUE_TYPE = os.getenv("JIRA_ISSUE_TYPE", "Task")

# Jira Cloud REST API v3 endpoints used by this module.
_CREATE_ISSUE_PATH = "/rest/api/3/issue"
_SEARCH_JQL_PATH = "/rest/api/3/search/jql"

# Jira labels only allow letters, numbers, hyphens and underscores, so an
# email is converted into a label by replacing everything else.
_NON_LABEL_CHARS = re.compile(r"[^a-z0-9_-]+")
_EMAIL_LABEL_PREFIX = "reporter-"

# Jira truncates long summaries awkwardly in list views, so a caller-
# supplied summary is still capped as a safety net.
_SUMMARY_MAX_LEN = 100

# requests.post should never hang indefinitely if Jira is unreachable.
_REQUEST_TIMEOUT_SECONDS = 10

# SmartDesk AI's priority scale (per the ticket-creation brief) is
# Low/Medium/High/Critical. Jira Cloud's default scheme has no "Critical"
# level, so it is mapped onto Jira's highest built-in level, "Highest".
_PRIORITY_TO_JIRA = {
    "Low": "Low",
    "Medium": "Medium",
    "High": "High",
    "Critical": "Highest",
}
_DEFAULT_PRIORITY = "Medium"


@dataclass
class TicketResult:
    """Outcome of attempting to create a Jira ticket."""

    success: bool
    issue_key: str | None = None
    issue_url: str | None = None
    error: str | None = None


@dataclass
class TicketStatus:
    """A single ticket's current status, as returned by a status lookup.

    description is the plain-text rendering of Jira's ADF description
    field, included alongside status/priority/summary so the same lookup
    can also feed ticketing.ticket_agent's duplicate check, which needs
    more than the one-line summary to judge whether a new draft describes
    the same underlying issue as a ticket the employee already has open.
    """

    issue_key: str
    summary: str
    status: str
    priority: str
    issue_url: str
    description: str = ""


def _email_to_label(employee_email: str) -> str:
    """Convert an employee's email into a valid Jira label.

    The same conversion is used both when tagging a new ticket at creation
    time and when searching for that employee's tickets later, so the two
    always agree on what label a given email maps to.

    Args:
        employee_email: The employee's email address.

    Returns:
        A Jira-safe label uniquely derived from the email.
    """
    sanitized = _NON_LABEL_CHARS.sub("-", employee_email.strip().lower())
    return f"{_EMAIL_LABEL_PREFIX}{sanitized}"


def _require_config() -> None:
    """Raise a clear error if any required Jira setting is missing.

    Fails fast with a readable message instead of letting requests raise
    an opaque connection or auth error later.
    """
    required = {
        "JIRA_BASE_URL": JIRA_BASE_URL,
        "JIRA_EMAIL": JIRA_EMAIL,
        "JIRA_API_TOKEN": JIRA_API_TOKEN,
        "JIRA_PROJECT_KEY": JIRA_PROJECT_KEY,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise RuntimeError(
            "Missing Jira configuration in .env: " + ", ".join(missing)
        )


def _build_description_adf(
    description: str, employee_email: str, category: str
) -> dict:
    """Build the issue description in Atlassian Document Format (ADF).

    Jira's REST API v3 requires rich-text fields such as description to be
    sent as ADF, a structured JSON document, rather than a plain string.

    Args:
        description: The detailed ticket description (e.g. a summary of
            the conversation so far).
        employee_email: The employee's email, for linking the ticket to them.
        category: The routed KB category ("IT Support" or "HR Policies").

    Returns:
        An ADF document with one paragraph per line of context.
    """
    lines = [
        f"Category: {category}",
        f"Reported by: {employee_email}",
        "",
        description,
        "",
        "This ticket was created automatically by SmartDesk AI because the "
        "question could not be confidently answered from the knowledge base.",
    ]
    return {
        "type": "doc",
        "version": 1,
        "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": line}]}
            for line in lines
            if line
        ],
    }


def _adf_to_text(adf: dict | None) -> str:
    """Flatten an ADF description back to plain text for display/comparison.

    This is the inverse of _build_description_adf's paragraph-per-line
    shape: Jira always returns description as ADF, never as the plain
    string it was sent as, so anything that needs to read a description
    back (e.g. the duplicate check) has to undo that structure first.

    Args:
        adf: An Atlassian Document Format document, or None/{} if the
            ticket has no description.

    Returns:
        The document's text, one line per paragraph.
    """
    if not adf:
        return ""
    lines = []
    for node in adf.get("content", []):
        text = "".join(
            part.get("text", "") for part in node.get("content", [])
        )
        if text:
            lines.append(text)
    return "\n".join(lines)


def create_ticket(
    employee_email: str,
    summary: str,
    description: str,
    category: str,
    priority: str = _DEFAULT_PRIORITY,
) -> TicketResult:
    """Create a Jira issue carrying the fields the ticket brief requires.

    Args:
        employee_email: The employee's email. Mandatory: used to link the
            ticket back to them and, later, to look up ticket status.
        summary: A short, one-line ticket title. Mandatory.
        description: A detailed description, e.g. a summary of the
            conversation so far. Mandatory.
        category: "IT Support" or "HR Policies". Recommended; used both as
            a Jira field and folded into the description for triage.
        priority: One of "Low", "Medium", "High", "Critical". Optional;
            defaults to "Medium" if not supplied or inferred by the caller.

    Returns:
        A TicketResult with the created issue key and URL on success, or
        a TicketResult with success=False and an error message on failure.
    """
    _require_config()

    url = f"{JIRA_BASE_URL}{_CREATE_ISSUE_PATH}"
    jira_priority = _PRIORITY_TO_JIRA.get(priority, _DEFAULT_PRIORITY)
    payload = {
        "fields": {
            "project": {"key": JIRA_PROJECT_KEY},
            "summary": summary[:_SUMMARY_MAX_LEN],
            "description": _build_description_adf(description, employee_email, category),
            "issuetype": {"name": JIRA_ISSUE_TYPE},
            "priority": {"name": jira_priority},
            # The label is how search_tickets_by_email() finds this ticket
            # again later, since Jira's reporter field expects a licensed
            # Jira user rather than an arbitrary employee email.
            "labels": [_email_to_label(employee_email)],
        }
    }

    # Jira Cloud authenticates with the account email as the username and
    # the API token as the password (HTTP Basic Auth), not OAuth.
    response = requests.post(
        url,
        json=payload,
        auth=(JIRA_EMAIL, JIRA_API_TOKEN),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=_REQUEST_TIMEOUT_SECONDS,
    )

    if response.status_code != 201:
        return TicketResult(success=False, error=f"{response.status_code}: {response.text}")

    issue_key = response.json()["key"]
    issue_url = f"{JIRA_BASE_URL}/browse/{issue_key}"
    return TicketResult(success=True, issue_key=issue_key, issue_url=issue_url)


def search_tickets_by_email(
    employee_email: str, only_open: bool = False
) -> list[TicketStatus]:
    """Look up the tickets a given employee has raised, newest first.

    This is the "read operation" from the SmartDesk AI brief: an employee
    asks for their ticket status by email rather than by remembering a
    ticket key. ticketing.ticket_agent's duplicate check reuses this same
    lookup (with only_open=True) rather than a separate query, since
    "does this employee already have a similar ticket" only cares about
    ones still being worked.

    Args:
        employee_email: The employee's email address.
        only_open: If True, restrict to tickets whose status category is
            not "Done" -- i.e. still To Do or In Progress under whatever
            workflow this Jira project uses. statusCategory is Jira's own
            stable abstraction over custom status names, so this filter
            doesn't need to know this project's actual workflow statuses.

    Returns:
        A list of TicketStatus entries, one per matching ticket. Empty if
        the employee has no matching tickets on record.
    """
    _require_config()

    label = _email_to_label(employee_email)
    jql = f'project = "{JIRA_PROJECT_KEY}" AND labels = "{label}"'
    if only_open:
        jql += ' AND statusCategory != "Done"'
    jql += " ORDER BY created DESC"
    payload = {
        "jql": jql,
        "fields": ["summary", "status", "priority", "description"],
        "maxResults": 20,
    }

    response = requests.post(
        f"{JIRA_BASE_URL}{_SEARCH_JQL_PATH}",
        json=payload,
        auth=(JIRA_EMAIL, JIRA_API_TOKEN),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=_REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    tickets = []
    for issue in response.json().get("issues", []):
        fields = issue["fields"]
        tickets.append(
            TicketStatus(
                issue_key=issue["key"],
                summary=fields["summary"],
                status=fields["status"]["name"],
                priority=fields["priority"]["name"],
                issue_url=f"{JIRA_BASE_URL}/browse/{issue['key']}",
                description=_adf_to_text(fields.get("description")),
            )
        )
    return tickets


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(
            "Usage: python -m ticketing.jira_client <email> <summary> "
            "<description> <category> [priority]"
        )
        sys.exit(1)

    cli_email, cli_summary, cli_description, cli_category = sys.argv[1:5]
    cli_priority = sys.argv[5] if len(sys.argv) > 5 else _DEFAULT_PRIORITY
    cli_result = create_ticket(
        cli_email, cli_summary, cli_description, cli_category, cli_priority
    )
    if cli_result.success:
        print(f"Created ticket {cli_result.issue_key}: {cli_result.issue_url}")
    else:
        print(f"Failed to create ticket: {cli_result.error}")
