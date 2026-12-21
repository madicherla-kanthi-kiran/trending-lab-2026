"""MCP-style tool server/client demo (JSON-RPC 2.0, stdlib only).

This is a local, in-process illustration of the tool-calling pattern:
discover tools, validate arguments against a declared schema, invoke,
and return structured errors. It is not a full protocol implementation
and opens no network sockets.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, dict[str, Any]]  # name -> {type, required}
    handler: Callable[..., Any]


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


class ToolServer:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool: {tool.name}")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in sorted(self._tools.values(), key=lambda x: x.name)
        ]

    def _error(self, req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        if request.get("jsonrpc") != "2.0" or "method" not in request:
            return self._error(req_id, -32600, "invalid request")
        method, params = request["method"], request.get("params") or {}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method != "tools/call":
            return self._error(req_id, -32601, f"method not found: {method}")
        tool = self._tools.get(params.get("name", ""))
        if tool is None:
            return self._error(req_id, -32602, f"unknown tool: {params.get('name')}")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return self._error(req_id, -32602, "arguments must be an object")
        for name, spec in tool.parameters.items():
            if spec.get("required") and name not in args:
                return self._error(req_id, -32602, f"missing required argument: {name}")
            if name in args and not _TYPE_CHECKS.get(spec.get("type", "string"), lambda v: True)(args[name]):
                return self._error(req_id, -32602, f"argument {name} must be {spec.get('type')}")
        unknown = set(args) - set(tool.parameters)
        if unknown:
            return self._error(req_id, -32602, f"unknown arguments: {sorted(unknown)}")
        try:
            result = tool.handler(**args)
        except Exception as exc:  # tool errors are reported, not raised across the wire
            return self._error(req_id, -32000, f"{type(exc).__name__}: {exc}")
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": result, "isError": False}}

    def handle_json(self, payload: str) -> str:
        try:
            request = json.loads(payload)
        except json.JSONDecodeError as exc:
            return json.dumps(self._error(None, -32700, f"parse error: {exc}"))
        return json.dumps(self.handle(request))


class ToolClient:
    """Client that talks to a server through serialized JSON (like a wire)."""

    def __init__(self, server: ToolServer) -> None:
        self._server = server
        self._next_id = 0

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        raw = self._server.handle_json(
            json.dumps({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}})
        )
        response = json.loads(raw)
        if "error" in response:
            raise RuntimeError(f"[{response['error']['code']}] {response['error']['message']}")
        return response["result"]

    def list_tools(self) -> list[dict[str, Any]]:
        return self._rpc("tools/list")["tools"]

    def call(self, name: str, **arguments: Any) -> Any:
        return self._rpc("tools/call", {"name": name, "arguments": arguments})["content"]


# --- Example tools -------------------------------------------------------

def _calculator(expression: str) -> float:
    if not re.fullmatch(r"[0-9+\-*/().\s%]+", expression):
        raise ValueError("only arithmetic characters are allowed")
    value = eval(expression, {"__builtins__": {}}, {})  # charset-validated above
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expression did not produce a finite number")
    return float(value)


def _text_stats(text: str) -> dict[str, Any]:
    words = re.findall(r"\b\w+\b", text.lower())
    return {
        "characters": len(text),
        "words": len(words),
        "unique_words": len(set(words)),
        "sentences": len(re.findall(r"[.!?]+", text)),
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_demo_server() -> ToolServer:
    server = ToolServer()
    server.register(Tool("calculator", "Evaluate a basic arithmetic expression.",
                         {"expression": {"type": "string", "required": True}}, _calculator))
    server.register(Tool("text_stats", "Count characters, words and sentences.",
                         {"text": {"type": "string", "required": True}}, _text_stats))
    server.register(Tool("sha256", "SHA-256 hex digest of text.",
                         {"text": {"type": "string", "required": True}}, _sha256))
    return server
