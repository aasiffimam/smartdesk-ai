"""Standalone MCP server exposing Sky Net Tech's Jira ticketing as tools.

This is a second, independent way to reach the same Jira operations that
ticketing/jira_client.py already provides -- it does not change how
SmartDesk AI's own agent creates or looks up tickets (agent/nodes.py still
calls jira_client.py directly, in-process, which is simpler and faster for
that purpose). What this adds is letting *any* MCP-capable client (Claude
Desktop, Claude Code, another agent) create or look up Sky Net Tech Jira
tickets on its own, outside of SmartDesk AI's chat flow entirely.

Requires the same JIRA_* environment variables as ticketing/jira_client.py
(see that module's docstring and .env.example).

Usage (add to an MCP client's config, e.g. claude_desktop_config.json):
    {
      "mcpServers": {
        "smartdesk-jira": {
          "command": "<path to .venv>/Scripts/python.exe",
          "args": ["-m", "ticketing.mcp_server"]
        }
      }
    }

Or run directly for local testing: python -m ticketing.mcp_server
"""

from mcp.server.fastmcp import FastMCP

from ticketing.jira_client import create_ticket, search_tickets_by_email

mcp = FastMCP(
    "smartdesk-jira",
    instructions=(
        "Create and look up Jira support tickets for Sky Net Tech "
        "Solutions employees. Every ticket is tagged with a label derived "
        "from the employee's email, since Jira has no native reporter-by-"
        "email field; use the same email to create and to look up a "
        "ticket later."
    ),
)


@mcp.tool()
def create_jira_ticket(
    employee_email: str,
    summary: str,
    description: str,
    category: str,
    priority: str = "Medium",
) -> dict:
    """Create a Jira support ticket for an employee.

    Args:
        employee_email: The employee's email, used to link and later look
            up the ticket.
        summary: A short, one-line ticket title.
        description: A detailed description of the issue.
        category: "IT Support" or "HR Policies".
        priority: One of "Low", "Medium", "High", "Critical".

    Returns:
        On success: {"success": True, "issue_key": ..., "issue_url": ...}.
        On failure: {"success": False, "error": ...}.
    """
    result = create_ticket(employee_email, summary, description, category, priority)
    if not result.success:
        return {"success": False, "error": result.error}
    return {"success": True, "issue_key": result.issue_key, "issue_url": result.issue_url}


@mcp.tool()
def find_jira_tickets(employee_email: str) -> list[dict]:
    """Look up every Jira ticket raised by an employee, newest first.

    Args:
        employee_email: The employee's email address.

    Returns:
        A list of {"issue_key", "summary", "status", "priority",
        "issue_url"} dicts, one per matching ticket; empty if none.
    """
    tickets = search_tickets_by_email(employee_email)
    return [
        {
            "issue_key": ticket.issue_key,
            "summary": ticket.summary,
            "status": ticket.status,
            "priority": ticket.priority,
            "issue_url": ticket.issue_url,
        }
        for ticket in tickets
    ]


if __name__ == "__main__":
    mcp.run()
