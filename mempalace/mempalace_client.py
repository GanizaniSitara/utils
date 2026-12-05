"""Read-only search client for a local MemPalace HTTP MCP endpoint."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from typing import Any

DEFAULT_MCP_URL = "http://127.0.0.1:8765/mcp"

# Arguments the mempalace_search schema accepts. Anything else is dropped
# rather than sent.
_SEARCH_ARG_ALLOWLIST = {
    "query",
    "context",
    "limit",
    "max_distance",
    "room",
    "wing",
    "source_file",
}


class MempalaceError(RuntimeError):
    """Raised for token/transport/protocol failures. Never carries the token."""


def load_url() -> str:
    return os.environ.get("MEMPALACE_MCP_HTTP_URL") or DEFAULT_MCP_URL


def load_token() -> str:
    return os.environ.get("MEMPALACE_MCP_HTTP_TOKEN", "")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _parse_response_body(raw: bytes) -> dict[str, Any]:
    """Return the JSON-RPC object from a plain-JSON or SSE-framed body."""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        raise MempalaceError("empty response body")

    # Plain JSON (the normal reply).
    try:
        return json.loads(text)
    except ValueError:
        pass

    # SSE framing: collect ``data:`` lines and return the first that parses to a
    # JSON-RPC object carrying a result or error.
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        chunk = line[len("data:"):].strip()
        if not chunk or chunk == "[DONE]":
            continue
        try:
            obj = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(obj, dict) and ("result" in obj or "error" in obj):
            return obj

    raise MempalaceError("could not parse JSON or SSE response")


def _post(payload: dict[str, Any], token: str, timeout: float, url: str) -> dict[str, Any]:
    endpoint = urlsplit(url)
    if (endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "::1"}
            or endpoint.username is not None or endpoint.password is not None):
        raise MempalaceError("expected a loopback HTTP endpoint")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            return _parse_response_body(response.read())
    except urllib.error.HTTPError as exc:
        # Read and discard the body so the socket closes cleanly; surface only
        # the status code, never any header/token material.
        try:
            exc.read()
        except Exception:
            pass
        raise MempalaceError(f"HTTP {exc.code} from mempalace") from None
    except urllib.error.URLError as exc:
        raise MempalaceError(f"transport error: {exc.reason}") from None
    except TimeoutError:
        raise MempalaceError("request timed out") from None


def _extract_result_text(rpc: dict[str, Any]) -> dict[str, Any]:
    """Pull the parsed tool payload out of a JSON-RPC tools/call result."""
    if "error" in rpc:
        message = ""
        err = rpc.get("error")
        if isinstance(err, dict):
            message = str(err.get("message", ""))
        raise MempalaceError(f"mempalace error: {message}")

    result = rpc.get("result")
    if not isinstance(result, dict):
        raise MempalaceError("missing result in response")

    content = result.get("content")
    if not isinstance(content, list) or not content:
        raise MempalaceError("empty tool content")

    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text", "")
            try:
                return json.loads(text)
            except ValueError as exc:
                raise MempalaceError("tool text was not JSON") from exc

    raise MempalaceError("no text content in tool result")


def search(
    query: str,
    context: str = "",
    *,
    limit: int = 5,
    max_distance: float | None = None,
    room: str | None = None,
    wing: str | None = None,
    source_file: str | None = None,
    timeout: float = 2.0,
    client_name: str = "mempalace-client",
    token: str | None = None,
    url: str | None = None,
) -> dict[str, Any]:
    """Call ``mempalace_search`` and return the parsed result payload.

    Enforces a single monotonic deadline. Raises ``MempalaceError`` on any
    token/transport/protocol failure; callers that must fail open should catch
    it. ``client_name`` is sent as MCP ``clientInfo.name`` for attribution, so
    the audit log can tell you which agent drove the search.
    """
    deadline = time.monotonic() + timeout

    if token is None:
        token = load_token()
    if url is None:
        url = load_url()

    arguments: dict[str, Any] = {"query": query[:250]}
    if context:
        arguments["context"] = context
    arguments["limit"] = limit
    if max_distance is not None:
        arguments["max_distance"] = max_distance
    if room:
        arguments["room"] = room
    if wing:
        arguments["wing"] = wing
    if source_file:
        arguments["source_file"] = source_file

    arguments = {k: v for k, v in arguments.items() if k in _SEARCH_ARG_ALLOWLIST}

    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "mempalace_search",
            "arguments": arguments,
            "_meta": {"clientInfo": {"name": client_name}},
        },
    }

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MempalaceError("deadline exceeded before request")

    rpc = _post(payload, token, timeout=remaining, url=url)
    return _extract_result_text(rpc)
