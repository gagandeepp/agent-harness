"""A minimal MCP client for stdio servers: JSON-RPC 2.0, one message per line.

Servers run on this machine, outside the sandbox, with whatever credentials their config gives
them. An agent holding an MCP tool that writes (create a PR, comment on a ticket) can act on the
outside world even in shadow mode, so grant those tools per agent and on purpose.
"""

import json
import os
import queue
import subprocess
import threading
from functools import partial
from pathlib import Path

from agent_harness import HarnessError
from agent_harness.definitions import McpServerDef
from agent_harness.tools import ToolError, truncate
from agent_harness.types import JsonObject, ToolSpec

PROTOCOL_VERSION = "2025-06-18"
REPLY_TIMEOUT = 120  # seconds


class McpServer:
    def __init__(self, definition: McpServerDef, stderr_log: Path) -> None:
        self.name = definition.name
        self._stderr_log = stderr_log
        self._stderr = stderr_log.open("w")
        try:
            self._process = subprocess.Popen(
                definition.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                text=True,
                env={**os.environ, **definition.env},
            )
        except OSError as error:
            self._stderr.close()
            raise HarnessError(f"MCP server '{self.name}' could not start: {error}") from error
        self._lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self._last_id = 0
        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "agent-harness", "version": "0.1.0"},
                },
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except (HarnessError, ToolError) as error:
            self.close()
            raise HarnessError(f"MCP server '{self.name}' failed its handshake: {error}") from error

    def tools(self) -> list[ToolSpec]:
        """The server's tools, named mcp__<server>__<tool>."""
        specs: list[ToolSpec] = []
        cursor = None
        while True:
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            for tool in result["tools"]:
                specs.append(
                    ToolSpec(
                        f"mcp__{self.name}__{tool['name']}",
                        tool.get("description", ""),
                        tool["inputSchema"],
                        partial(self.call, tool["name"]),
                    )
                )
            cursor = result.get("nextCursor")
            if not cursor:
                return specs

    def call(self, tool_name: str, /, **arguments: object) -> str:
        result = self._request("tools/call", {"name": tool_name, "arguments": arguments})
        text = "\n".join(
            block["text"] if block["type"] == "text" else f"[{block['type']} content omitted]"
            for block in result.get("content", [])
        )
        if result.get("isError"):
            raise ToolError(text)
        return truncate(text)

    def close(self) -> None:
        self._process.terminate()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._stderr.close()

    def _pump(self) -> None:
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _send(self, message: JsonObject) -> None:
        try:
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
        except OSError as error:
            raise HarnessError(f"MCP server '{self.name}' has exited; see {self._stderr_log}") from error

    def _request(self, method: str, params: JsonObject) -> JsonObject:
        self._last_id += 1
        request_id = self._last_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        while True:
            try:
                line = self._lines.get(timeout=REPLY_TIMEOUT)
            except queue.Empty:
                raise HarnessError(
                    f"MCP server '{self.name}' did not answer {method} within {REPLY_TIMEOUT}s"
                ) from None
            if line is None:
                raise HarnessError(f"MCP server '{self.name}' has exited; see {self._stderr_log}")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue  # some servers print a banner or log line on stdout
            if "method" in message:
                if "id" in message:
                    # A request from the server. Answer it so the server does not wait on us forever.
                    if message["method"] == "ping":
                        reply: JsonObject = {"result": {}}
                    else:
                        reply = {"error": {"code": -32601, "message": "not supported by this client"}}
                    self._send({"jsonrpc": "2.0", "id": message["id"], **reply})
                continue
            if message.get("id") != request_id:
                continue
            if "error" in message:
                raise ToolError(f"{method} failed: {message['error'].get('message', message['error'])}")
            return message["result"]
