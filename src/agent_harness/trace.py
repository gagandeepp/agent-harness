"""Observability: turn a run's events.jsonl into something a person can read.

The event log is the single source of truth for what happened: every model call with its
reasoning and token counts, every tool call with arguments, result and duration, every
compaction, stop, and gate. `render` prints it as a timeline followed by per-agent totals.
"""

from collections import defaultdict
from datetime import datetime

from agent_harness.types import JsonObject


def render(events: list[JsonObject]) -> str:
    start = datetime.fromisoformat(events[0]["ts"])
    lines = []
    for event in events:
        offset = (datetime.fromisoformat(event["ts"]) - start).total_seconds()
        text = _line(event)
        if text:
            lines.append(f"{int(offset // 60):02d}:{offset % 60:04.1f}  {text}")
    return "\n".join(lines) + "\n\n" + _totals(events)


def _line(event: JsonObject) -> str:
    kind = event["kind"]
    if kind == "stage":
        return f"STAGE {event['stage']} (attempt {event['attempt']})"
    if kind == "stage_skipped":
        return f"STAGE {event['stage']} skipped: already passed before this resume"
    if kind == "gate":
        detail = "" if event["passed"] else f": {_short(event['detail'], 100)}"
        return f"GATE {event['stage']} {'PASS' if event['passed'] else 'FAIL'}{detail}"
    if kind == "model" and event["purpose"] == "act":
        thought = f"  \"{_short(event['thought'], 70)}\"" if event["thought"] else ""
        cached = f" ({event['cached_tokens']} cached)" if event.get("cached_tokens") else ""
        cut_off = ", cut off at the output limit" if event.get("truncated") else ""
        return (
            f"  {event['agent']} step {event['step']}: model call, {event['input_tokens']} in{cached} / "
            f"{event['output_tokens']} out, {event['duration_ms']}ms{cut_off}{thought}"
        )
    if kind == "tool":
        arguments = ", ".join(f"{key}={_short(str(value), 40)!r}" for key, value in event["args"].items())
        status = "ok" if event["ok"] else f"ERROR {_short(event['result'], 60)}"
        return f"    {event['name']}({arguments}) -> {status}, {event['duration_ms']}ms"
    if kind == "compaction":
        return f"  {event['agent']} step {event['step']}: context {event['tier']} at {event['input_tokens']} input tokens"
    if kind == "restored":
        return f"  harness restored the reproducing test: {', '.join(event['files'])}"
    if kind == "agent_end" and event["stop_reason"] != "answered":
        return f"  {event['agent']} stopped: {event['stop_reason']} after {event['steps']} steps"
    if kind == "stopped":
        return f"STOPPED {_short(event['error'], 200)}"
    return ""


def _totals(events: list[JsonObject]) -> str:
    totals: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    model_of: dict[str, str] = {}
    for event in events:
        if event["kind"] == "model":
            model_of[event["agent"]] = event["model"]
            row = totals[event["agent"], event["model"]]
            row["calls"] += 1
            row["input"] += event["input_tokens"]
            row["cached"] += event.get("cached_tokens", 0)  # runs from before it was logged have none
            row["output"] += event["output_tokens"]
            row["model_ms"] += event["duration_ms"]
        elif event["kind"] == "tool":
            row = totals[event["agent"], model_of[event["agent"]]]
            row["tools"] += 1
            row["tool_errors"] += not event["ok"]
            row["tool_ms"] += event["duration_ms"]
    header = f"{'agent':<12}{'model':<28}{'calls':>6}{'in tok':>9}{'cached':>9}{'out tok':>9}{'tools':>7}{'errors':>8}{'model s':>9}{'tool s':>8}"
    rows = [
        f"{agent:<12}{model:<28}{row['calls']:>6}{row['input']:>9}{row['cached']:>9}{row['output']:>9}{row['tools']:>7}"
        f"{row['tool_errors']:>8}{row['model_ms'] / 1000:>9.1f}{row['tool_ms'] / 1000:>8.1f}"
        for (agent, model), row in totals.items()
    ]
    return "\n".join([header, *rows])


def _short(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."
