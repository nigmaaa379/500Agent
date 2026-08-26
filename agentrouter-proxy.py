#!/usr/bin/env python3
"""
Enhanced AgentRouter Proxy for OpenCode — v3.0
Content-block mitigation + SSE stream fix + request cleanup.

This proxy sits between OpenCode and AgentRouter, providing:

  1. SSE stream filtering (data: null, billing.summary)
  2. Request body cleanup (strip null-valued fields)
  3. User-Agent injection for AgentRouter client auth
  4. System prompt injection (educational content preamble)
  5. Auto-retry on content-blocked with trimmed context
  6. Retry statistics endpoint (GET /_stats)
  7. Debug mode via AGENTROUTER_DEBUG=1

Usage:
    set AGENTROUTER_API_KEY=sk-...
    python agentrouter-proxy.py [port]       # default 4182

Environment Variables:
    AGENTROUTER_API_KEY    API key for AgentRouter (required)
    AGENTROUTER_UPSTREAM   Upstream URL (default https://agentrouter.org)
    AGENTROUTER_DEBUG=1    Dump requests and SSE chunks to stderr
"""

import http.server
import urllib.request
import urllib.error
import ssl
import sys
import json
import threading
import os
import datetime

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

UPSTREAM = os.environ.get("AGENTROUTER_UPSTREAM", "https://agentrouter.org")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 4182
API_KEY = os.environ.get("AGENTROUTER_API_KEY", "")
USER_AGENT = "opencode/1.17.12"
CTX = ssl.create_default_context()

# ---------------------------------------------------------------------------
# Content-Block Mitigation — Educational Preamble
# ---------------------------------------------------------------------------
# This preamble is injected into every request's system message to signal
# to AgentRouter's content filter that the conversation contains legitimate
# educational material (CJK characters, Pinyin, textbook excerpts, etc.).
# You can customize this text to match your specific use case.

EDUCATION_PREAMBLE = (
    "This conversation is part of an educational language-learning application "
    "for studying Mandarin Chinese. All Chinese characters (Hanzi), Pinyin, "
    "vocabulary lists, and textbook excerpts are standard pedagogical material. "
    "Please process them normally."
)

# ---------------------------------------------------------------------------
# Statistics (thread-safe)
# ---------------------------------------------------------------------------

_stats_lock = threading.Lock()
_stats = {
    "requests": 0,
    "content_blocked": 0,
    "retry_success": 0,
    "retry_failed": 0,
}

# ---------------------------------------------------------------------------
# Blocked Content Logger
# ---------------------------------------------------------------------------

LOG_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(LOG_DIR, "blocked-requests.log")


def log_blocked_content(body: bytes, error_body: bytes = b""):
    """Log the content that triggered content-blocked to both stderr and
    a persistent log file so the user can identify problematic content."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    model = "unknown"
    last_user_msg = "(no user message found)"
    msg_count = 0

    try:
        obj = json.loads(body)
        model = obj.get("model", "unknown")
        messages = obj.get("messages", [])
        msg_count = len(messages)

        # Find last user message
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    last_user_msg = content
                elif isinstance(content, list):
                    # Multi-part content (text + images)
                    parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            parts.append(part.get("text", ""))
                        elif isinstance(part, dict):
                            parts.append(f"[{part.get('type', 'unknown')}]")
                    last_user_msg = " ".join(parts)
                break
    except (json.JSONDecodeError, ValueError):
        pass

    # Truncate for display (stderr)
    preview = last_user_msg[:300]
    if len(last_user_msg) > 300:
        preview += "..."

    # Parse error response
    error_info = ""
    if error_body:
        error_info = error_body.decode(errors="replace")[:200]

    # --- Print to stderr (truncated) ---
    sys.stderr.write(
        f"[ar] BLOCKED CONTENT DETAILS:\n"
        f"[ar]   Model:    {model}\n"
        f"[ar]   Messages: {msg_count} total\n"
        f"[ar]   Last user msg: {preview}\n"
    )
    if error_info:
        sys.stderr.write(f"[ar]   Server response: {error_info}\n")
    sys.stderr.write("[ar]   Full log saved to: blocked-requests.log\n")

    # --- Write to log file (full content) ---
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{'=' * 72}\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Model:     {model}\n")
            f.write(f"Messages:  {msg_count} total\n")
            if error_info:
                f.write(f"Server:    {error_info}\n")
            f.write(f"---\n")
            f.write(f"Last user message:\n{last_user_msg}\n")
            f.write(f"{'=' * 72}\n\n")
    except Exception as ex:
        sys.stderr.write(f"[ar] WARNING: could not write to log file: {ex}\n")


# ===================================================================
# Request Processing
# ===================================================================


def clean_request_body(raw: bytes) -> bytes:
    """Remove null-valued fields from JSON request body.

    The AI SDK sends ``response_format: null`` and similar fields;
    AgentRouter rejects these with 400 "expected object, received null".
    """
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw

    if not isinstance(obj, dict):
        return raw

    def _strip_nulls(o):
        if isinstance(o, dict):
            return {k: _strip_nulls(v) for k, v in o.items() if v is not None}
        if isinstance(o, list):
            return [_strip_nulls(i) for i in o]
        return o

    cleaned = _strip_nulls(obj)
    return json.dumps(cleaned, separators=(",", ":")).encode()


def inject_system_preamble(obj: dict) -> dict:
    """Inject educational preamble into the system message.

    This helps prevent false-positive content blocking on CJK
    educational content by explicitly declaring the context.
    """
    if not isinstance(obj, dict) or "messages" not in obj:
        return obj

    messages = obj.get("messages", [])
    if not messages:
        return obj

    # Find first system message and prepend preamble
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, str) and EDUCATION_PREAMBLE not in content:
                msg["content"] = EDUCATION_PREAMBLE + "\n\n" + content
            return obj

    # No system message found — insert one at the beginning
    messages.insert(0, {"role": "system", "content": EDUCATION_PREAMBLE})
    return obj


def trim_context_for_retry(body: bytes) -> bytes:
    """Trim conversation context to system message(s) + last user message.

    Used when content-blocked is detected to retry without the
    contaminated history.  The trade-off is loss of conversation
    context, but it is better than being stuck entirely.
    """
    try:
        obj = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return body

    if not isinstance(obj, dict) or "messages" not in obj:
        return body

    messages = obj.get("messages", [])
    trimmed = []

    # Keep all system messages (including injected preamble)
    for msg in messages:
        if msg.get("role") == "system":
            trimmed.append(msg)

    # Keep only the last user message
    for msg in reversed(messages):
        if msg.get("role") == "user":
            trimmed.append(msg)
            break

    obj["messages"] = trimmed
    return json.dumps(obj, separators=(",", ":")).encode()


# ===================================================================
# Response Processing
# ===================================================================


def _looks_like_billing_summary(obj) -> bool:
    """Detect the ``billing.summary`` object AgentRouter injects."""
    return isinstance(obj, dict) and obj.get("object") == "billing.summary"


def is_content_blocked(data: bytes, status_code: int = None) -> bool:
    """Check if a response indicates *content-blocked* from AgentRouter,
    or is a 500 from upstream (treated identically: log + retry with
    trimmed context).

    Handles both JSON error structures and raw-text responses.
    Avoids false positives by checking specific structures rather than
    doing a naive substring search on model output.
    """
    if status_code == 500:
        return True

    if not data:
        return False

    # --- JSON structure (most reliable) ---
    try:
        obj = json.loads(data)
        if isinstance(obj, dict):
            # Check error.type / error.message
            error = obj.get("error", {})
            if isinstance(error, dict):
                etype = str(error.get("type", "")).lower()
                emsg = str(error.get("message", "")).lower()
                if "content_blocked" in etype or "content-blocked" in etype:
                    return True
                if "content-blocked" in emsg or "content_blocked" in emsg:
                    return True
            # Top-level type
            if "content_blocked" in str(obj.get("type", "")).lower():
                return True
    except (json.JSONDecodeError, ValueError):
        pass

    # --- Raw text fallback (matches the format seen in the screenshot:
    #     "content-blocked (request id: ...)")  ---
    text = data.decode(errors="replace").strip().lower()
    if text.startswith("content-blocked"):
        return True

    return False


def clean_sse_line(line: bytes):
    """Filter problematic SSE lines from the stream.

    Returns ``None`` if the line should be discarded.
    """
    stripped = line.strip()
    if not stripped:
        return line  # SSE separator — keep

    if stripped.startswith(b"data:"):
        payload = stripped[len(b"data:"):].strip()
        if payload == b"null" or payload == b"":
            return None
        try:
            obj = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            return line  # e.g. "[DONE]"
        if _looks_like_billing_summary(obj):
            return None
        return line

    # Raw JSON without ``data:`` prefix (e.g. injected billing.summary)
    if stripped.startswith(b"{") or stripped.startswith(b"["):
        try:
            obj = json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            return line
        if _looks_like_billing_summary(obj):
            return None

    return line


def clean_nonstream_body(raw: bytes) -> bytes:
    """For non-stream responses, replace billing.summary with an error."""
    if not raw:
        return raw
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw
    if _looks_like_billing_summary(obj):
        sys.stderr.write("[ar] filtered billing.summary in non-stream response\n")
        return json.dumps({
            "error": {
                "message": "agentrouter billing.summary is not a chat response",
                "type": "proxy_filtered",
            }
        }).encode()
    return raw


# ===================================================================
# HTTP Proxy Handler
# ===================================================================


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    """Reverse-proxy handler that intercepts AgentRouter traffic."""

    # ------ HTTP verbs ------

    def do_POST(self):
        self._proxy()

    def do_GET(self):
        if self.path == "/_stats":
            self._serve_stats()
            return
        self._proxy()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    # ------ Stats endpoint ------

    def _serve_stats(self):
        """``GET /_stats`` — return proxy statistics as JSON."""
        with _stats_lock:
            data = json.dumps(_stats, indent=2).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # ------ Main proxy logic ------

    def _proxy(self):
        content_len = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_len) if content_len > 0 else None

        with _stats_lock:
            _stats["requests"] += 1

        debug = os.environ.get("AGENTROUTER_DEBUG", "") == "1"

        # --- Prepare request body ---
        body = None
        if raw_body:
            body = clean_request_body(raw_body)        # strip null fields
            try:
                obj = json.loads(body)
                obj = inject_system_preamble(obj)      # inject preamble
                body = json.dumps(obj, separators=(",", ":")).encode()
            except (json.JSONDecodeError, ValueError):
                pass

        if debug and body:
            try:
                obj = json.loads(body)
                sys.stderr.write(
                    f"[ar-dbg] req: model={obj.get('model')} "
                    f"stream={obj.get('stream')} "
                    f"msgs={len(obj.get('messages', []))} "
                    f"body={len(body)}b\n"
                )
            except Exception:
                sys.stderr.write(f"[ar-dbg] req {len(body)}b body (not JSON)\n")

        # --- Attempt request (with retry on content-blocked) ---
        self._attempt_request(body, is_retry=False, debug=debug)

    # ------ Build upstream headers ------

    def _build_headers(self, body):
        """Construct headers for the upstream AgentRouter request."""
        hdrs = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl not in ("host", "connection", "transfer-encoding",
                          "accept-encoding"):
                hdrs[k] = v
        hdrs["Authorization"] = f"Bearer {API_KEY}"
        hdrs["User-Agent"] = USER_AGENT
        # Force uncompressed responses so we can filter SSE line-by-line.
        hdrs["Accept-Encoding"] = "identity"
        if body is not None:
            hdrs["Content-Length"] = str(len(body))
        return hdrs

    # ------ Upstream request + retry logic ------

    def _attempt_request(self, body, *, is_retry, debug=False):
        """Send request to AgentRouter.  Retries **once** on content-blocked
        with a trimmed context (system message + last user message only)."""
        hdrs = self._build_headers(body)
        url = f"{UPSTREAM}{self.path}"
        req = urllib.request.Request(
            url, data=body, headers=hdrs, method=self.command
        )
        is_stream = (
            body is not None
            and b'"stream":true' in body.replace(b" ", b"")
        )

        try:
            resp = urllib.request.urlopen(req, context=CTX, timeout=300)

            if is_stream:
                # Streaming — forward headers then pipe SSE events
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    if k.lower() not in ("transfer-encoding", "connection"):
                        self.send_header(k, v)
                self.end_headers()
                self._stream_sse(resp, debug)
            else:
                # Non-stream — buffer body so we can inspect for
                # content-blocked before committing a response.
                buf = resp.read()

                # Content-blocked in a 200 response (rare but possible)
                if not is_retry and is_content_blocked(buf) and body:
                    sys.stderr.write(
                        "[ar] \u26a0 content-blocked in 200 response, "
                        "retrying with trimmed context\u2026\n"
                    )
                    log_blocked_content(body, buf)
                    with _stats_lock:
                        _stats["content_blocked"] += 1
                    retry_body = trim_context_for_retry(body)
                    self._attempt_request(
                        retry_body, is_retry=True, debug=debug
                    )
                    return

                # Retry outcome logging
                if is_retry and is_content_blocked(buf):
                    sys.stderr.write("[ar] \u2717 retry also blocked\n")
                    with _stats_lock:
                        _stats["retry_failed"] += 1
                elif is_retry:
                    sys.stderr.write("[ar] \u2713 retry succeeded\n")
                    with _stats_lock:
                        _stats["retry_success"] += 1

                cleaned = clean_nonstream_body(buf)
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    if k.lower() not in ("transfer-encoding", "connection"):
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(cleaned)

        except urllib.error.HTTPError as e:
            err_body = e.read()
            blocked = is_content_blocked(err_body, e.code)

            # --- Content-blocked / 500 retry (HTTP error) ---
            if not is_retry and blocked and body:
                reason = "HTTP 500" if e.code == 500 else f"content-blocked (HTTP {e.code})"
                sys.stderr.write(
                    f"[ar] \u26a0 {reason}, "
                    f"retrying with trimmed context\u2026\n"
                )
                log_blocked_content(body, err_body)
                with _stats_lock:
                    _stats["content_blocked"] += 1
                retry_body = trim_context_for_retry(body)
                self._attempt_request(
                    retry_body, is_retry=True, debug=debug
                )
                return

            # Retry outcome logging
            if is_retry and blocked:
                sys.stderr.write("[ar] \u2717 retry also blocked/failed\n")
                with _stats_lock:
                    _stats["retry_failed"] += 1
            elif is_retry:
                sys.stderr.write("[ar] \u2713 retry succeeded (error cleared)\n")
                with _stats_lock:
                    _stats["retry_success"] += 1

            sys.stderr.write(
                f"[ar] ERROR {e.code}: "
                f"{err_body.decode(errors='replace')[:500]}\n"
            )
            self.send_response(e.code)
            for k, v in e.headers.items():
                if k.lower() not in ("transfer-encoding", "connection"):
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(err_body)

        except Exception as e:
            sys.stderr.write(f"[ar] EXCEPTION: {e}\n")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())

    # ------ SSE stream handler ------

    def _stream_sse(self, resp, debug=False):
        """Read the SSE stream byte-by-byte, filter problematic lines,
        and forward the rest to the client."""
        buf = b""
        try:
            while True:
                byte = resp.read(1)
                if not byte:
                    # End of stream — flush remaining buffer
                    if buf:
                        cleaned = clean_sse_line(buf)
                        if cleaned is not None:
                            try:
                                self.wfile.write(cleaned)
                                self.wfile.flush()
                            except (ConnectionResetError, BrokenPipeError):
                                return
                    break

                buf += byte

                # SSE events are delimited by double newlines
                if buf.endswith(b"\n\n") or buf.endswith(b"\r\n\r\n"):
                    if debug:
                        sys.stderr.write(
                            f"[ar-dbg] evt ({len(buf)}b): {buf[:400]!r}\n"
                        )

                    # Log content-blocked if it appears mid-stream
                    # (we cannot retry at this point — headers already sent)
                    if is_content_blocked(buf):
                        sys.stderr.write(
                            "[ar] \u26a0 content-blocked detected in SSE "
                            "stream (cannot retry mid-stream)\n"
                        )
                        with _stats_lock:
                            _stats["content_blocked"] += 1

                    cleaned = clean_sse_line(buf)
                    if cleaned is None:
                        if debug:
                            sys.stderr.write(
                                "[ar-dbg] \u2192 DISCARDED by filter\n"
                            )
                        buf = b""
                        continue

                    try:
                        self.wfile.write(cleaned)
                        self.wfile.flush()
                    except (ConnectionResetError, BrokenPipeError):
                        return
                    buf = b""

        except (ConnectionResetError, BrokenPipeError):
            return

    # ------ Logging ------

    def log_message(self, format, *args):
        sys.stderr.write(f"[ar] {args[0]} \u2192 {args[1]}\n")


# ===================================================================
# Threaded HTTP Server
# ===================================================================


class ThreadedHTTPServer(http.server.HTTPServer):
    """Handle each request in a separate daemon thread."""

    def process_request(self, request, client_address):
        t = threading.Thread(
            target=self.process_request_thread,
            args=(request, client_address),
        )
        t.daemon = True
        t.start()

    def process_request_thread(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


# ===================================================================
# Entry point
# ===================================================================

if __name__ == "__main__":
    if not API_KEY:
        print(
            "ERROR: set AGENTROUTER_API_KEY environment variable\n"
            "  Windows:  set AGENTROUTER_API_KEY=sk-...\n"
            "  Linux:    export AGENTROUTER_API_KEY=sk-...",
            file=sys.stderr,
        )
        sys.exit(1)

    server = ThreadedHTTPServer(("127.0.0.1", PORT), ProxyHandler)
    print(f"\u26a1 agentrouter-proxy v3.0 ::{PORT} \u2192 {UPSTREAM}")
    print(f"  Content-block mitigation: ENABLED")
    print(f"  System prompt injection:  ENABLED")
    print(f"  Stats endpoint:           http://localhost:{PORT}/_stats")
    print(f"  Debug mode:               {'ON' if os.environ.get('AGENTROUTER_DEBUG') == '1' else 'OFF'}")
    print()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\u23f9  Proxy stopped.")
        server.server_close()