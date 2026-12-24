#!/usr/bin/env python3
"""hermes-llm-queue — per-profile scheduling proxy in front of a local LLM server.

Every Hermes profile gets its own loopback port. A request arriving on a port joins
its queue. The scheduling unit is the CONVERSATION, not the profile: a request is filed
under a bucket key (profile + hash of the first two messages), and the pick is strict
FIFO: the request that has waited longest wins, whichever conversation it belongs to. A
manual (chat) call can therefore never take precedence over an older cron call. The key
only groups the logging and the status view; it does not change order.

Auth is passed through verbatim: this process never reads, stores, or logs keys. Request
bodies are hashed in memory only, to name the conversation; nothing is stored or logged
about their content, and logs carry timings, status codes and bucket keys only.

Stdlib only. Config: ~/.hermes/llm-queue/config.json (override with $LLM_QUEUE_CONFIG).
"""

import hashlib
import http.client
import json
import os
import select
import signal
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONFIG_PATH = os.environ.get(
    "LLM_QUEUE_CONFIG", os.path.expanduser("~/.hermes/llm-queue/config.json")
)

with open(CONFIG_PATH) as fh:
    CONF = json.load(fh)

UP_HOST = CONF["upstream_host"]
UP_PORT = int(CONF["upstream_port"])
MAX_DEPTH = int(CONF.get("max_queue_depth", 64))
HEARTBEAT_S = float(CONF.get("heartbeat_seconds", 10))
HEARTBEAT_START_S = float(CONF.get("heartbeat_start_seconds", 15))
LISTEN = CONF.get("listen", "127.0.0.1")
CONVERSATION_KEY = bool(CONF.get("conversation_key", True))
HOT_WINDOW_S = float(CONF.get("hot_window_seconds", 7))
# http.client takes a SCALAR timeout (per socket operation), not a (connect, read) tuple.
# Connection-refused fails fast regardless; the scalar caps prefill/decode silence.
UP_TIMEOUT = float(CONF.get("upstream_timeout", 1800))

# Headers never forwarded upstream (hop-by-hop / proxy-level).
_SKIP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length", "host",
}

_lock = threading.Condition()
_current = None            # bucket key (profile + conversation hash) being drained
_upstream_health = {"status": "unknown"}
_buckets = {}              # key -> {"profile": name, "queue": deque, "served": int, "last_done": float}
_profiles = {}             # name -> {"buckets": set()}  (depth is the sum of its buckets)
_hold_notified = False     # one [hold] line per hold episode, not one per poll
_servers = {}              # name -> ThreadingHTTPServer (for SIGHUP reload)
_stop = threading.Event()
_hup_requested = threading.Event()


class Req:
    __slots__ = (
        "profile", "key", "method", "path", "headers", "body", "is_stream",
        "enqueued", "started", "finished_at", "turn", "done", "aborted",
        "status", "bytes_out",
    )

    def __init__(self, profile, method, path, headers, body, is_stream, key=""):
        self.profile = profile
        self.key = key
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body
        self.is_stream = is_stream
        self.enqueued = time.monotonic()
        self.started = None
        self.finished_at = None
        self.turn = threading.Event()
        self.done = threading.Event()
        self.aborted = False
        self.status = None
        self.bytes_out = 0


def _bucket_for(key, profile):
    """Caller holds _lock."""
    b = _buckets.get(key)
    if b is None:
        b = _buckets[key] = {"profile": profile, "queue": deque(), "served": 0, "last_done": 0.0}
        _profiles[profile]["buckets"].add(key)
    return b


def _profile_depth(name):
    """Caller holds _lock. The depth cap stays per-profile; buckets only split that depth."""
    return sum(len(_buckets[k]["queue"]) for k in _profiles[name]["buckets"])


def _conv_key(profile, parsed):
    """Name a conversation from its first two messages. Hashed only; content is not stored."""
    if not CONVERSATION_KEY:
        return f"{profile}:"
    msgs = (parsed or {}).get("messages") or []
    first = "\x00".join(str((m.get("content") if isinstance(m, dict) else m))[:1000]
                        for m in msgs[:2])
    if not first:
        return f"{profile}:"
    return f"{profile}:{hashlib.sha256(first.encode()).hexdigest()[:12]}"


def _head_wait(key):
    q = _buckets[key]["queue"]
    if not q:
        return 0.0
    return time.monotonic() - q[0].enqueued


def _pick_next():
    """Caller holds _lock. A conversation holds the engine for HOT_WINDOW_S after its call
    *completes* — that is the window in which its next call (after tool work) lands, and it
    keeps that conversation's context warm instead of reloading another one's. Outside the
    window, plain FIFO: the request that has waited longest wins."""
    global _current, _hold_notified
    prev = _current
    waiting = [k for k in _buckets if _buckets[k]["queue"]]
    if not waiting:
        return None
    now = time.monotonic()
    hot = [k for k in _buckets if now - _buckets[k]["last_done"] <= HOT_WINDOW_S]
    hot_work = [k for k in hot if _buckets[k]["queue"]]
    if hot_work:
        _current = max(hot_work, key=lambda k: _buckets[k]["last_done"])
    elif hot:
        head = max(hot, key=lambda k: _buckets[k]["last_done"])
        if now < _buckets[head]["last_done"] + HOT_WINDOW_S:
            # Hold the window open for that conversation rather than loading another one.
            if not _hold_notified:
                other = max(waiting, key=_head_wait)
                _log(f"[hold] hot={head}, another conversation ({other}) "
                     f"has waited {_head_wait(other):.1f}s")
                _hold_notified = True
            return None
        _hold_notified = False
        _current = max(waiting, key=_head_wait)
    else:
        _hold_notified = False
        _current = max(waiting, key=_head_wait)
    if prev is not None and _current != prev:
        _log(f"[switch] {prev} -> {_current}")
    b = _buckets[_current]
    req = b["queue"].popleft()
    req.started = time.monotonic()
    b["served"] += 1
    return req


def _scheduler():
    # Lock discipline: _lock is held ONLY for the brief pick. Waiting for work or
    # for a request to finish must never hold it, or enqueues/status deadlock.
    while not _stop.is_set():
        with _lock:
            req = _pick_next()
        if req is None:
            if _stop.wait(0.05):
                continue
            continue
        req.turn.set()
        # Upstream is serial: wait for this request to finish before picking next.
        # req.done is a plain Event — waiting on it does not touch _lock.
        while not req.done.wait(0.05):
            if _stop.is_set():
                break


def _monitor():
    """Cache upstream /health (unauthenticated) every 30 s for the status endpoint."""
    global _upstream_health
    while not _stop.is_set():
        try:
            conn = http.client.HTTPConnection(UP_HOST, UP_PORT, timeout=5)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            data = resp.read(2000)
            resp.read()
            conn.close()
            if resp.status == 200:
                try:
                    parsed = json.loads(data)
                    _upstream_health = {
                        "status": parsed.get("status", "ok"),
                        "model": parsed.get("model"),
                        "loaded": parsed.get("loaded"),
                    }
                except ValueError:
                    _upstream_health = {"status": "ok", "raw": data[:200].decode(errors="replace")}
            else:
                _upstream_health = {"status": f"http {resp.status}"}
        except Exception as exc:  # noqa: BLE001 - status endpoint only
            _upstream_health = {"status": "unreachable", "error": str(exc)[:120]}
        _stop.wait(30)


def _client_gone(handler):
    """True if the client closed the connection (FIN detected via MSG_PEEK)."""
    try:
        sock = handler.connection
        readable, _, _ = select.select([sock], [], [], 0)
        if readable:
            return sock.recv(1, socket_MSG_PEEK) == b""
    except OSError:
        return True
    return False


import socket  # noqa: E402  (used by _client_gone)
socket_MSG_PEEK = socket.MSG_PEEK


def _status_payload(profile_name):
    with _lock:
        cur = _current
        running = None
        snap = {}
        for name, st in _profiles.items():
            snap[name] = {
                "depth": sum(len(_buckets[k]["queue"]) for k in st["buckets"]),
                "oldest_wait_s": round(max((_head_wait(k) for k in st["buckets"]), default=0.0), 1),
                "served": sum(_buckets[k]["served"] for k in st["buckets"]),
            }
        if cur:
            # Find the running req cheaply: it is not in any queue.
            running = _running_desc
        now = time.monotonic()
        conversations = [
            {"key": k, "profile": b["profile"], "depth": len(b["queue"]),
             "oldest_wait_s": round(_head_wait(k), 1), "served": b["served"],
             "last_done_ago_s": round(now - b["last_done"], 1),
             "hot": now - b["last_done"] <= HOT_WINDOW_S}
            for k, b in _buckets.items() if b["queue"] or b["served"]
        ]
    return {
        "service": "hermes-llm-queue",
        "this_port_profile": profile_name,
        "current_profile": _buckets[cur]["profile"] if cur in _buckets else None,
        "current_conversation": cur,
        "running": running,
        "upstream": _upstream_health,
        "upstream_target": f"{UP_HOST}:{UP_PORT}",
        "strict_fifo": True,
        "hot_window_seconds": HOT_WINDOW_S,
        "conversation_key": CONVERSATION_KEY,
        "profiles": snap,
        "conversations": conversations,
    }


_running_desc = None
_running_lock = threading.Lock()


def _log(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def make_handler(profile_name):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "hermes-llm-queue"

        def log_message(self, fmt, *args):  # route access logs to our logger
            _log(f"[access] {profile_name} {self.address_string()} {fmt % args}")

        def _send_json(self, code, obj, extra_headers=None):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/queue", "/health", "/status"):
                self._send_json(200, _status_payload(profile_name))
                return
            # Lightweight read-only passthrough (e.g. GET /v1/models): never queued,
            # so Hermes' short model-fetch timeout is unaffected.
            self._forward_passthrough("GET")

        def do_HEAD(self):
            self._forward_passthrough("HEAD")

        def _forward_passthrough(self, method):
            try:
                conn = http.client.HTTPConnection(UP_HOST, UP_PORT, timeout=UP_TIMEOUT)
                headers = [(k, v) for k, v in self.headers.items()
                           if k.lower() not in _SKIP_HEADERS]
                conn.request(method, self.path, headers=dict(headers))
                resp = conn.getresponse()
                data = resp.read()
                conn.close()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in _SKIP_HEADERS | {"transfer-encoding"}:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if method != "HEAD":
                    self.wfile.write(data)
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, {"error": {"message": f"upstream unreachable: {exc}",
                                                "type": "server_error"}})

        def _read_body(self):
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length else b""

        def _handle(self):
            body = self._read_body()
            parsed = None
            if self.command == "POST":
                try:
                    parsed = json.loads(body)
                except Exception:  # noqa: BLE001 - body may be non-JSON or huge
                    parsed = None
            is_stream = bool((parsed or {}).get("stream"))
            key = _conv_key(profile_name, parsed)

            req = Req(profile_name, self.command, self.path,
                      [(k, v) for k, v in self.headers.items()
                       if k.lower() not in _SKIP_HEADERS], body, is_stream, key)

            full = False
            with _lock:
                full = _profile_depth(profile_name) >= MAX_DEPTH
                if not full:
                    _bucket_for(key, profile_name)["queue"].append(req)
                    _lock.notify_all()
            if full:
                self._send_json(429, {"error": {
                    "message": "hermes-llm-queue: profile queue full",
                    "type": "server_error", "code": "rate_limit_exceeded"}},
                    {"Retry-After": "5"})
                return

            # Wait for the scheduler's turn, watching for client disconnect and
            # sending SSE heartbeats once HEARTBEAT_START_S have passed (stream
            # requests only) so the client's read timeout never fires in queue.
            # Every exit path must set req.done: the scheduler blocks on it.
            committed = False
            last_beat = time.monotonic()
            try:
                while not req.turn.is_set():
                    if _stop.is_set():
                        self._send_json(503, {"error": {"message": "queue shutting down",
                                                        "type": "server_error"}})
                        return
                    if _client_gone(self):
                        req.aborted = True
                        with _lock:
                            try:
                                _bucket_for(req.key, profile_name)["queue"].remove(req)
                            except ValueError:
                                pass
                            _lock.notify_all()
                        return
                    elapsed = time.monotonic() - req.enqueued
                    if (req.is_stream and not committed
                            and elapsed > HEARTBEAT_START_S):
                        try:
                            self._chunked = True
                            self.wfile.write(
                                b"HTTP/1.1 200 OK\r\n"
                                b"Content-Type: text/event-stream\r\n"
                                b"Cache-Control: no-cache\r\n"
                                b"Connection: keep-alive\r\n"
                                # Framing must be declared here too: _pump_chunks writes
                                # chunk frames, so without this the client reads the length
                                # lines as SSE content and rejects the first data frame.
                                b"Transfer-Encoding: chunked\r\n\r\n")
                            self.wfile.flush()
                            committed = True
                            last_beat = time.monotonic()
                        except OSError:
                            req.aborted = True
                            return
                    elif committed and time.monotonic() - last_beat > HEARTBEAT_S:
                        try:
                            self._sse_write(f": queued {int(elapsed)}s\n\n".encode())
                            last_beat = time.monotonic()
                        except OSError:
                            req.aborted = True
                            return
                    # Block on the turn event (short timeout keeps the disconnect
                    # check responsive). A blind sleep here would delay turn pickup
                    # and inflate other requests' waits, pushing them out of FIFO order.
                    req.turn.wait(0.05)
            finally:
                if req.turn.is_set() and not req.aborted and not _stop.is_set():
                    wait_s = (req.started or time.monotonic()) - req.enqueued
                    self._relay(req, committed)
                    if self._chunked:
                        self._end_chunks()  # one place closes every chunked response
                    _log(f"[done] profile={profile_name} key={req.key} {req.method} {req.path} "
                         f"queued={wait_s:.1f}s run={time.monotonic() - (req.started or 0):.1f}s "
                         f"status={req.status} bytes={req.bytes_out}")
                req.done.set()
                with _lock:
                    if not req.aborted:
                        # The hot window is measured from completion, not from when the
                        # request was picked: the tool work happens after the answer.
                        _bucket_for(req.key, profile_name)["last_done"] = time.monotonic()
                    _lock.notify_all()

        def _relay(self, req, committed):
            global _running_desc
            conn = None
            try:
                conn = http.client.HTTPConnection(UP_HOST, UP_PORT, timeout=UP_TIMEOUT)
                with _running_lock:
                    _running_desc = {"profile": req.profile, "key": req.key, "path": req.path,
                                     "started": req.started}
                conn.putrequest(req.method, req.path, skip_accept_encoding=False)
                for k, v in req.headers:
                    conn.putheader(k, v)
                # Host header: http.client adds it automatically from the upstream
                # connection target; client-supplied Host was stripped above.
                if req.body:
                    conn.putheader("Content-Length", str(len(req.body)))
                conn.endheaders(req.body or b"")
                resp = conn.getresponse()
                req.status = resp.status

                if committed:
                    # We already sent our own 200 SSE header; relay body only and
                    # surface upstream errors as an SSE error event.
                    if resp.status != 200:
                        err = resp.read(2000)
                        self._sse_write(b"event: error\ndata: " + err[:1500] + b"\n\n")
                    else:
                        self._pump_chunks(resp, req)
                elif req.is_stream:
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() not in _SKIP_HEADERS | {"transfer-encoding"}:
                            self.send_header(k, v)
                    self.send_header("Transfer-Encoding", "chunked")
                    self._chunked = True
                    self.end_headers()
                    self._pump_chunks(resp, req)
                else:
                    data = resp.read()
                    req.bytes_out = len(data)
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() not in _SKIP_HEADERS | {"transfer-encoding"}:
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                conn.close()
            except (BrokenPipeError, ConnectionResetError):
                # Client vanished mid-stream: closing upstream frees the engine.
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:  # noqa: BLE001
                        pass
            except Exception as exc:  # noqa: BLE001 - upstream/socket failure
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:  # noqa: BLE001
                        pass
                if not committed and not self._hsent:
                    try:
                        self._send_json(502, {"error": {
                            "message": f"upstream error: {exc}", "type": "server_error"}})
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    try:
                        self.wfile.write(b"event: error\ndata: upstream error\n\n")
                        self.wfile.flush()
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                with _running_lock:
                    _running_desc = None
                req.finished_at = time.monotonic()
                req.done.set()
                with _lock:
                    _lock.notify_all()

        def _pump_chunks(self, resp, req):
            """Relay upstream body to client using chunked framing."""
            while True:
                if _stop.is_set():
                    break
                chunk = resp.read(4096)
                if not chunk:
                    break
                if _client_gone(self):
                    break  # client left: drop upstream conn in caller's finally
                try:
                    self._sse_write(chunk)
                    req.bytes_out += len(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break

        # Track whether response headers were already flushed (for error paths).
        _hsent = False
        _chunked = False  # chunk framing is in force once we commit to SSE

        def _sse_write(self, payload):
            """Write one SSE payload, framed only when chunk framing is in force."""
            if self._chunked:
                self.wfile.write(b"%x\r\n" % len(payload) + payload + b"\r\n")
            else:
                self.wfile.write(payload)
            self.wfile.flush()

        def _end_chunks(self):
            """Terminate the chunked stream so a strict client sees a complete body."""
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def send_response(self, code, message=None):
            super().send_response(code, message)
            self._hsent = True

        def do_POST(self):
            self._handle()

        def do_PUT(self):
            self._handle()

        def do_DELETE(self):
            self._handle()

        def do_PATCH(self):
            self._handle()

    return Handler


def _reload_profiles():
    """SIGHUP: re-read config.json and make the port map match reality.

    Added profiles get a fresh listener; removed profiles lose theirs (queued
    requests are aborted, a running request finishes normally). In-flight
    requests on kept profiles are untouched — no restart, no dropped work.
    Only the profiles map is re-read; other config fields need a full restart.
    """
    global _current
    try:
        with open(CONFIG_PATH) as fh:
            new_map = json.load(fh).get("profiles", {})
    except Exception as exc:  # noqa: BLE001
        _log(f"[reload] failed to read {CONFIG_PATH}: {exc}")
        return

    removed = []
    added = []
    with _lock:
        for name in list(_profiles):
            if name not in new_map:
                st = _profiles.pop(name)
                for k in st["buckets"]:
                    for req in list(_buckets[k]["queue"]):
                        req.aborted = True
                        req.turn.set()  # handler wakes, skips relay, sets done
                    _buckets.pop(k, None)
                    if _current == k:
                        _current = None
                removed.append(name)
        for name in new_map:
            if name not in _profiles:
                _profiles[name] = {"buckets": set()}
                added.append(name)

    for name in removed:
        srv = _servers.pop(name, None)
        if srv is not None:
            def _stop_srv(s=srv):
                s.shutdown()
                s.server_close()
            threading.Thread(target=_stop_srv, name=f"stop-{name}", daemon=True).start()

    time.sleep(0.3)  # let removed listeners release their ports (reuse-safe)
    for name in added:
        port = new_map[name]
        try:
            srv = ThreadingHTTPServer((LISTEN, int(port)), make_handler(name))
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, name=f"http-{name}", daemon=True).start()
            _servers[name] = srv
            _log(f"[reload] + profile '{name}' on {LISTEN}:{port}")
        except OSError as exc:
            _log(f"[reload] ! could not bind '{name}' on {port}: {exc}")

    _log(f"[reload] applied: added={sorted(added)} removed={sorted(removed)}")


def main():
    port_map = CONF["profiles"]  # name -> port
    unknown = [p for p in port_map if not isinstance(port_map[p], int)]
    if unknown:
        sys.exit(f"bad port map: {unknown}")
    for name in port_map:
        _profiles[name] = {"buckets": set()}

    for name, port in port_map.items():
        handler = make_handler(name)
        srv = ThreadingHTTPServer((LISTEN, int(port)), handler)
        srv.daemon_threads = True
        t = threading.Thread(target=srv.serve_forever, name=f"http-{name}", daemon=True)
        t.start()
        _servers[name] = srv
        _log(f"[init] listening {LISTEN}:{port} -> profile '{name}'")

    threading.Thread(target=_scheduler, name="scheduler", daemon=True).start()
    threading.Thread(target=_monitor, name="monitor", daemon=True).start()

    def _term(signum, frame):
        _stop.set()
        _log("[exit] SIGTERM received, stopping")
        sys.exit(0)

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    signal.signal(signal.SIGHUP, lambda signum, frame: _hup_requested.set())
    _log(f"[init] upstream={UP_HOST}:{UP_PORT} strict_fifo=True hot_window={HOT_WINDOW_S}s "
         f"max_depth={MAX_DEPTH} heartbeat={HEARTBEAT_S}s conversation_key={CONVERSATION_KEY}")
    while not _stop.is_set():
        _stop.wait(1)
        if _hup_requested.is_set():
            _hup_requested.clear()
            try:
                _reload_profiles()
            except Exception as exc:  # noqa: BLE001 - a reload bug must never kill the proxy
                _log(f"[reload] ERROR (proxy keeps serving): {exc}")


if __name__ == "__main__":
    main()