#!/usr/bin/env python3
"""Tests for hermes-llm-queue: hot window, FIFO order, SSE heartbeat, 429 backpressure,
auth pass-through, GET passthrough, status endpoint. Stdlib only.

Run: python3 test_queue.py   (spins up a fake upstream + the proxy on test ports)
"""

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PROXY = os.path.join(HERE, "proxy.py")

arrivals = []          # (label, auth_header) in upstream arrival order
arrival_lock = threading.Lock()
upstream_sleep = [0.3]  # mutable so phases can retune


def reset_arrivals():
    with arrival_lock:
        arrivals.clear()


def get_arrivals():
    with arrival_lock:
        return [a[0] for a in arrivals]


def get_auths():
    with arrival_lock:
        return [a[1] for a in arrivals]


class FakeUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = b'{"status":"ok","model":"fake-model","loaded":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = b'{"data":[{"id":"fake-model","object":"model"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        label = self.headers.get("X-Test-Label", "?")
        auth = self.headers.get("Authorization")
        with arrival_lock:
            arrivals.append((label, auth))
            idx = len(arrivals)
        is_stream = False
        try:
            is_stream = bool(json.loads(raw).get("stream"))
        except Exception:
            pass
        time.sleep(upstream_sleep[0])
        if is_stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(3):
                chunk = f"data: tok{i}\n\n".encode()
                self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        else:
            body = json.dumps({"id": idx, "arrival_order": idx,
                               "choices": [{"message": {"content": "hi"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def start_upstream():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]


def post(port, label, stream=False, auth="Bearer test123", timeout=60, conv=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    # A conversation is named by its FIRST TWO messages, which stay fixed across its
    # turns; the turn marker therefore sits after them. conv=None = its own conversation.
    if conv:
        msgs = [{"role": "system", "content": f"conv-{conv}"},
                {"role": "user", "content": f"opening-{conv}"},
                {"role": "user", "content": label}]
    else:
        msgs = [{"role": "system", "content": f"conv-{label}"},
                {"role": "user", "content": label}]
    body = json.dumps({"model": "fake-model", "stream": stream, "messages": msgs}).encode()
    headers = {"Authorization": auth, "Content-Type": "application/json",
               "X-Test-Label": label}
    conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, data, hdrs


def start_proxy(config_overrides, port_a, port_b):
    cfg = {
        "upstream_host": "127.0.0.1",
        "upstream_port": UPSTREAM_PORT,
        "listen": "127.0.0.1",
        "hot_window_seconds": 0,
        "max_queue_depth": 64,
        "heartbeat_seconds": 10,
        "heartbeat_start_seconds": 15,
        "upstream_timeout": 30,
        "profiles": {"alpha": port_a, "beta": port_b},
    }
    cfg.update(config_overrides)
    cfg_path = os.path.join(HERE, f"test-config-{port_a}.json")
    with open(cfg_path, "w") as fh:
        json.dump(cfg, fh)
    env = dict(os.environ, LLM_QUEUE_CONFIG=cfg_path)
    proc = subprocess.Popen([sys.executable, PROXY], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # wait for ports
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port_a), timeout=0.5).close()
            socket.create_connection(("127.0.0.1", port_b), timeout=0.5).close()
            return proc, cfg_path
        except OSError:
            time.sleep(0.1)
    out = proc.stdout.read() if proc.poll() is not None else ""
    raise RuntimeError(f"proxy did not start: {out}")


def stop_proxy(proc):
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


FAILURES = []


def _decode_chunks(body):
    """Decode chunk framing; returns None if framing bytes leaked into the body."""
    out = b""
    i = 0
    while i < len(body):
        nl = body.find(b"\r\n", i)
        if nl < 0:
            return None
        try:
            n = int(body[i:nl], 16)
        except ValueError:
            return None  # a length line read as content, not framing
        if n == 0:
            return out
        out += body[nl + 2:nl + 2 + n]
        i = nl + 2 + n + 2
    return None  # no terminating chunk


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def phase_drain(port_a, port_b):
    reset_arrivals()
    results = {}

    def fire(label):
        results[label] = post(port_a if label.startswith("A") else port_b, label,
                               conv=label[0])

    t = threading.Thread(target=fire, args=("A1",)); t.start(); time.sleep(0.15)
    for lbl in ("A2", "A3", "B1", "B2"):
        threading.Thread(target=fire, args=(lbl,)).start()
        time.sleep(0.05)
    t.join()
    for lbl in ("A2", "A3", "B1", "B2"):
        time.sleep(0.4)
    time.sleep(1.0)
    check("all 5 requests reached upstream", len(get_arrivals()) == 5,
          f"only {len(get_arrivals())} arrived: {get_arrivals()}")
    check("strict FIFO: order follows arrival across conversations",
          get_arrivals() == ["A1", "A2", "A3", "B1", "B2"], str(get_arrivals()))
    check("auth passed through verbatim",
          len(get_auths()) == 5 and all(a == "Bearer test123" for a in get_auths()),
          str(get_auths()))
    check("all requests succeeded",
          len(results) == 5 and all(v[0] == 200 for v in results.values()),
          str({k: v[0] for k, v in results.items()}))


def phase_models_and_status(port_a, port_b):
    conn = http.client.HTTPConnection("127.0.0.1", port_a, timeout=10)
    conn.request("GET", "/v1/models", headers={"Authorization": "Bearer test123"})
    resp = conn.getresponse()
    data = resp.read(); conn.close()
    check("GET /v1/models passthrough", resp.status == 200 and b"fake-model" in data)

    conn = http.client.HTTPConnection("127.0.0.1", port_b, timeout=10)
    conn.request("GET", "/queue")
    resp = conn.getresponse()
    data = json.loads(resp.read()); conn.close()
    check("status endpoint reports profiles",
          resp.status == 200 and "alpha" in data.get("profiles", {})
          and "beta" in data.get("profiles", {}), str(data)[:200])


def phase_fifo_across_profiles(port_a, port_b):
    reset_arrivals()
    # Strict FIFO across profiles: B1 arrives before A2 and A3, so B wins even though
    # conversation A is the one being served.
    def fire(port, label):
        post(port, label, conv=label[0])

    threading.Thread(target=fire, args=(port_a, "A1")).start()
    time.sleep(0.15)
    threading.Thread(target=fire, args=(port_b, "B1")).start()
    time.sleep(0.10)
    threading.Thread(target=fire, args=(port_a, "A2")).start()
    time.sleep(0.10)
    threading.Thread(target=fire, args=(port_a, "A3")).start()
    time.sleep(4.0)
    check("strict FIFO across profiles: older waiter outranks the served conversation",
          len(get_arrivals()) == 4 and get_arrivals() == ["A1", "B1", "A2", "A3"],
          str(get_arrivals()))


def phase_heartbeat(port_a, port_b):
    # A1 blocks upstream 2s; A2 (stream) queues and must get SSE heartbeats while waiting.
    threading.Thread(target=lambda: post(port_a, "H1")).start()
    time.sleep(0.3)

    body = json.dumps({"model": "fake-model", "stream": True,
                       "messages": [{"role": "user", "content": "H2"}]}).encode()
    s = socket.create_connection(("127.0.0.1", port_a), timeout=15)
    s.sendall(
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port_a}\r\n"
        f"Authorization: Bearer test123\r\nContent-Type: application/json\r\n"
        f"X-Test-Label: H2\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    s.settimeout(15)
    t0 = time.monotonic()
    events = []
    buf = b""
    try:
        while time.monotonic() - t0 < 12:
            chunk = s.recv(65536)
            if not chunk:
                break
            events.append((time.monotonic() - t0, chunk))
            buf += chunk
            if buf.count(b"data: tok") >= 3:
                break
    except socket.timeout:
        pass
    try:
        s.settimeout(1)
        buf += s.recv(65536)  # the terminating chunk, if it arrives
    except (socket.timeout, OSError):
        pass
    s.close()
    first_comment_t = next((t for t, c in events if b": queued" in c), None)
    check("stream heartbeat while queued", first_comment_t is not None and first_comment_t < 1.5,
          f"first_comment_t={first_comment_t}")
    check("stream body fully relayed", buf.count(b"data: tok") >= 3, buf[:200].decode(errors="replace"))
    hdr, _, body = buf.partition(b"\r\n\r\n")
    check("committed heartbeat response declares chunked framing",
          b"transfer-encoding: chunked" in hdr.lower(), hdr.decode(errors="replace"))
    decoded = _decode_chunks(body)
    check("heartbeat path: framing decodes as framing, not as stream content",
          decoded is not None and decoded.count(b"data: tok") >= 3, repr(buf[:200]))


def phase_429(port_a, port_b):
    reset_arrivals()
    results = {}

    def fire(lbl):
        results[lbl] = post(port_a, lbl)

    threading.Thread(target=fire, args=("F1",)).start(); time.sleep(0.1)
    for lbl in ("F2", "F3", "F4"):
        threading.Thread(target=fire, args=(lbl,)).start()
        time.sleep(0.05)
    time.sleep(6.0)
    codes = sorted(v[0] for v in results.values())
    check("queue-full backpressure: 3x200 + 1x429", codes == [200, 200, 200, 429], str(codes))
    rejected = [lbl for lbl, v in results.items() if v[0] == 429]
    retry = results[rejected[0]][2].get("retry-after") if rejected else None
    check("429 carries Retry-After", retry == "5", f"rejected={rejected} retry={retry}")


def post_conv(port, conv, label, timeout=60):
    return post(port, label, timeout=timeout, conv=conv)


def phase_conversation_key(port_a):
    reset_arrivals()
    # Arrival order interleaves two conversations in ONE profile. Drain must keep each
    # conversation's calls together — this is the whole point of the bucket key.
    threads = []
    for lbl in ("A1", "B1", "A2", "B2"):
        t = threading.Thread(target=post_conv, args=(port_a, lbl[0], lbl))
        threads.append(t)
        t.start()
        time.sleep(0.05)
    for t in threads:
        t.join()
    check("conversation key: status names conversations, order stays arrival order",
          len(get_arrivals()) == 4 and get_arrivals() == ["A1", "B1", "A2", "B2"],
          str(get_arrivals()))

    conn = http.client.HTTPConnection("127.0.0.1", port_a, timeout=10)
    conn.request("GET", "/queue")
    resp = conn.getresponse()
    data = json.loads(resp.read())
    conn.close()
    keys = [c["key"] for c in data.get("conversations", [])]
    check("status endpoint names conversations", len(keys) >= 2, str(data)[:200])


def phase_fifo_within_profile(port_a):
    reset_arrivals()
    # Strict FIFO inside ONE profile: C2 (a cron job) arrives while C1 (a manual chat) is
    # being served, and C1's own next request must not outrank C2's older wait.
    threads = [threading.Thread(target=post_conv, args=(port_a, "C", "C1a"))]
    threads[0].start()
    time.sleep(0.15)
    threads.append(threading.Thread(target=post_conv, args=(port_a, "D", "C2a")))
    threads[-1].start()
    time.sleep(0.10)
    threads.append(threading.Thread(target=post_conv, args=(port_a, "C", "C1b")))
    threads[-1].start()
    time.sleep(0.10)
    threads.append(threading.Thread(target=post_conv, args=(port_a, "C", "C1c")))
    threads[-1].start()
    for t in threads:
        t.join()
    check("strict FIFO inside one profile: older waiter outranks the served conversation",
          len(get_arrivals()) == 4 and get_arrivals() == ["C1a", "C2a", "C1b", "C1c"],
          str(get_arrivals()))


def phase_hot_window(port_a):
    reset_arrivals()
    # Conversation X is served; Y's request is older, so FIFO would take it next. But X is
    # inside its hot window (measured from completion), so X's own next call keeps the engine.
    threading.Thread(target=post_conv, args=(port_a, "X", "X1")).start()
    time.sleep(0.1)
    threading.Thread(target=post_conv, args=(port_a, "Y", "Y1")).start()
    time.sleep(0.2)
    threading.Thread(target=post_conv, args=(port_a, "X", "X2")).start()
    time.sleep(3.0)
    check("hot window: X keeps the engine over an older waiter from Y",
          len(get_arrivals()) == 3 and get_arrivals() == ["X1", "X2", "Y1"], str(get_arrivals()))

    # X's next call lands after the window closes, so plain FIFO takes the older waiter.
    reset_arrivals()
    threading.Thread(target=post_conv, args=(port_a, "X", "X3")).start()
    time.sleep(0.1)
    threading.Thread(target=post_conv, args=(port_a, "Y", "Y2")).start()
    time.sleep(1.1)  # X3 completes ~0.6, window closes ~1.1, X4 lands after that
    threading.Thread(target=post_conv, args=(port_a, "X", "X4")).start()
    time.sleep(3.0)
    check("hot window expires: FIFO takes the older waiter",
          len(get_arrivals()) == 3 and get_arrivals() == ["X3", "Y2", "X4"], str(get_arrivals()))


def main():
    global UPSTREAM_PORT
    upstream, UPSTREAM_PORT = start_upstream()

    # Phase 1: FIFO order across conversations + auth
    upstream_sleep[0] = 0.3
    proc, cfg = start_proxy({}, 18210, 18211)
    try:
        phase_drain(18210, 18211)
        phase_models_and_status(18210, 18211)
    finally:
        stop_proxy(proc); os.unlink(cfg)

    # Phase 2: FIFO across profiles — the older waiter wins over the served conversation
    upstream_sleep[0] = 0.6
    proc, cfg = start_proxy({}, 18212, 18213)
    try:
        phase_fifo_across_profiles(18212, 18213)
    finally:
        stop_proxy(proc); os.unlink(cfg)

    # Phase 3: heartbeat + streaming (heartbeat_start 0.4, upstream sleep 2.0)
    upstream_sleep[0] = 2.0
    proc, cfg = start_proxy({"heartbeat_start_seconds": 0.4, "heartbeat_seconds": 0.2},
                            18214, 18215)
    try:
        phase_heartbeat(18214, 18215)
    finally:
        stop_proxy(proc); os.unlink(cfg)

    # Phase 4: 429 backpressure (max_depth 2, upstream sleep 1.2)
    upstream_sleep[0] = 1.2
    proc, cfg = start_proxy({"max_queue_depth": 2}, 18216, 18217)
    try:
        phase_429(18216, 18217)
    finally:
        stop_proxy(proc); os.unlink(cfg)

    # Phase 5: conversation key + strict FIFO inside one profile (chat vs cron)
    upstream_sleep[0] = 0.6
    proc, cfg = start_proxy({}, 18218, 18219)
    try:
        phase_conversation_key(18218)
        phase_fifo_within_profile(18218)
    finally:
        stop_proxy(proc); os.unlink(cfg)

    # Phase 6: hot window measured from completion (window 0.5, upstream sleep 0.6)
    proc, cfg = start_proxy({"hot_window_seconds": 0.5}, 18220, 18221)
    try:
        phase_hot_window(18220)
    finally:
        stop_proxy(proc); os.unlink(cfg)

    upstream.shutdown()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()