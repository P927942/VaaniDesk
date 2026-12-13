# Latency

## Definition

**Voice-to-voice latency** = the moment the caller *stops speaking* → the moment the first byte of reply audio leaves the server.

- "Stops speaking" is the VAD `SPEECH_END` timestamp **back-dated to when silence began**, not when silence was confirmed. Measuring from detection would quietly hide the ~400 ms VAD window.
- Not included (not observable server-side): PSTN/telephony transport and Twilio's jitter buffer, typically 100–200 ms. The load test (`loadtest/concurrent_calls.py`) measures from the client side of the WebSocket instead, which captures server queueing under load.

## Stage breakdown (recorded for every turn)

| Stage | From → To | Typical driver | Levers |
|---|---|---|---|
| `endpointing` | speech end → STT `speech_final` | Deepgram `endpointing_ms` | lower endpointing; rely on semantic EOT for safety |
| `eot_wait` | `speech_final` → commit | `complete_wait_ms` / `incomplete_wait_ms` | heuristic (0 ms of compute) vs LLM classifier |
| `llm_ttft` | commit → first token | model, prompt length, region | small model, short system prompt, prompt caching, keep the connection warm |
| `first_chunk` | first token → first speakable chunk | sentence length | clause-level first chunk (`first_clause_min_chars`) |
| `tts_ttfb` | chunk → first audio byte | TTS provider | persistent WebSocket, direct μ-law output (no transcoding) |

## Optimizations implemented

1. **Streaming everywhere.** No stage waits for the previous one to finish.
2. **Sentence/clause chunking.** TTS starts after the first clause, not the full reply.
3. **Persistent TTS socket per call.** No TLS/WebSocket handshake per sentence.
4. **μ-law 8 kHz straight from TTS.** Zero transcoding on the output path.
5. **Filler phrase on tool calls.** Tool round-trips (an extra LLM call) are masked by "One moment, let me check". The `filler_used` flag marks these turns so they are reported separately, rather than hidden in the average.
6. **Short replies by design.** The prompt caps replies at 1–2 sentences, and evals track words per turn.
7. **Local VAD for barge-in.** About 120 ms reaction, independent of STT latency.
8. **Cancelled LLM streams are closed**, so an interrupted reply stops consuming tokens and connection capacity.

## Reporting

```bash
make report     # reads runs/calls/*.json, prints p50/p95 per stage, writes docs/latency_breakdown.png
```

Report p50 **and** p95, and the number of turns measured. Report tool turns and non-tool turns separately if they differ a lot.
