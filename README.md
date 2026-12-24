# hermes-llm-queue

Single-worker scheduling proxy in front of a local OpenAI-compatible LLM server.
One conversation gets the engine at a time, so a shared local model does not
re-prefill its context on every call.

- Each profile has its own loopback port; requests are filed under a
  conversation bucket key (profile + hash of the first two messages, in memory
  only — content is never stored or logged).
- A conversation holds the engine for `hot_window_seconds` (default 7) after its
  call completes, so its next call keeps its context warm. Outside the window the
  pick is strict FIFO: the request that has waited longest wins.
- Depth cap per profile -> 429 + `Retry-After`.
- Queued streamed requests get SSE comment heartbeats so client read timeouts
  never fire; chunked framing is declared at commit so a strict client decodes it
  as framing, not as body content.
- Auth headers are forwarded verbatim; this process never reads or logs keys.

Stdlib only. No dependencies.

## Run

    cp config.example.json config.json    # set upstream + profile ports
    python3 proxy.py
    curl -s http://127.0.0.1:8210/queue   # running conversation, per-bucket depth and wait

Tunables: `hot_window_seconds`, `max_queue_depth`, `heartbeat_seconds`,
`heartbeat_start_seconds`, `upstream_timeout`, `conversation_key`.

## Tests

    python3 test_queue.py

18 checks: hot window honored from completion, FIFO resumes when it expires,
FIFO across conversations and profiles, heartbeat + chunked framing, 429,
auth pass-through, GET passthrough, status endpoint.

## Licence

MIT
