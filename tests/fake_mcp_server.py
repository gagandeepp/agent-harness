"""A stdio MCP server with one tool, `echo`. It pings the client before answering tools/list."""

import json
import sys


def send(message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)


for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request or "method" not in request:  # a notification, or the reply to our ping
        continue
    method, params = request["method"], request.get("params", {})
    if method == "initialize":
        result = {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fake", "version": "0"}}
    elif method == "tools/list":
        send({"id": "server-1", "method": "ping"})
        result = {"tools": [{
            "name": "echo", "description": "Echo text back",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        }]}
    elif method == "tools/call" and params["name"] == "echo" and "text" in params["arguments"]:
        result = {"content": [{"type": "text", "text": f"echo: {params['arguments']['text']}"}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "text is required"}], "isError": True}
    else:
        send({"id": request["id"], "error": {"code": -32601, "message": "method not found"}})
        continue
    send({"id": request["id"], "result": result})
