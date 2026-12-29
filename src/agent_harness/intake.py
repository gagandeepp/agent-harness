"""Turns a Jira ticket or an intent.md into the one shape the pipelines understand."""

import base64
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agent_harness import HarnessError, require_env
from agent_harness.tools import ToolError, confine


@dataclass(frozen=True)
class WorkItem:
    kind: Literal["bugfix", "feature"]
    ref: str  # Jira key, or a slug of the intent title; names the branch
    title: str
    body: str
    intent_path: str = ""  # repo-relative; set for features


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def from_jira(key: str) -> WorkItem:
    """Fetch a ticket with JIRA_BASE_URL, JIRA_EMAIL and JIRA_API_TOKEN from the environment."""
    base = require_env("JIRA_BASE_URL").rstrip("/")
    credentials = f"{require_env('JIRA_EMAIL')}:{require_env('JIRA_API_TOKEN')}"
    # API v2 returns the description as plain text; v3 returns Atlassian Document Format.
    request = urllib.request.Request(
        f"{base}/rest/api/2/issue/{key}?fields=summary,description",
        headers={"authorization": "Basic " + base64.b64encode(credentials.encode()).decode()},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            fields = json.load(response)["fields"]
    except urllib.error.URLError as error:  # includes HTTP errors: a wrong key, an expired token
        raise HarnessError(f"could not fetch {key} from {base}: {error}") from error
    return WorkItem("bugfix", key, f"{key}: {fields['summary']}", fields["description"] or "")


def from_intent(root: Path, path: str) -> WorkItem:
    """Read an intent file that is committed in the target repo."""
    try:
        file = confine(root, path)  # a repo could commit a link to a private file on this machine
    except ToolError as error:
        raise HarnessError(f"cannot read the intent file: {error}") from error
    if not file.is_file():
        raise HarnessError(f"{path} does not exist in the repository")
    body = file.read_text()
    heading = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
    title = heading.group(1).strip() if heading else Path(path).stem
    return WorkItem("feature", slug(title), title, body, intent_path=path)
