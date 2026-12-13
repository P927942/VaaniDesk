# Architecture

## Components

| Layer | Module | Responsibility |
|---|---|---|
| Transport | `transport/twilio_ws.py` | Twilio Media Streams: parse `start/media/mark/stop`; send `media/mark/clear`; hang up or transfer via REST |
| Codec | `transport/audio_codec.py` | G.711 μ-law ⇄ PCM16, resampling, RMS |
| VAD | `speech/vad.py` | Per-frame speech score (energy or Silero) → hysteresis → `SPEECH_START/END` (back-dated to true onset/offset) |
| STT | `speech/stt/deepgram.py` | Streaming `nova-3`, `language=multi`, interim results, `speech_final`, `UtteranceEnd`, keep-alive, reconnect |
| Turn-taking | `turn/` | Utterance buffer, semantic end of turn, barge-in policy |
| Agent | `agent/agent.py` | Streaming LLM loop with tool calls (up to N rounds), usage accounting |
| Tools | `agent/tools/` | Availability, booking, find, reschedule, cancel, knowledge search, transfer, end call |
| Guardrails | `agent/guardrails.py` | Hard confirmation gate on state-changing tools |
| Sentence chunker | `llm/sentence_chunker.py` | Token stream → speakable sentences (clause-level for the first chunk) |
| TTS | `speech/tts/cartesia.py` | One WebSocket per call, one `context_id` per sentence, μ-law 8 kHz output, cancellable |
| Orchestrator | `pipeline/orchestrator.py` | Owns conversation state; single event loop; response tasks |
| Observability | `observability/` | Turn latency, Prometheus, cost, JSON call traces |

## Concurrency model

```
 transport.events() ─┐
 stt.events()  ──────┼──►  asyncio.Queue[Event]  ──►  _handle(ev)   (single consumer: owns all state)
 ticker (50 ms) ─────┤                                    │
 EOT timers ─────────┘                                    └─► spawns/cancels  _run_response(task)
                                                                 LLM → chunker → TTS → transport
```

Every producer only publishes events. A single consumer processes them in order, so no state is ever touched by two coroutines at once. That removes a whole class of race conditions, such as "the user interrupted at the same moment the last sentence finished". Agent replies run as cancellable tasks. Cancelling one closes the LLM HTTP stream, so no tokens are billed after an interruption, and it cancels the TTS context.

## State machine of a call

```
          greeting
             │
             ▼
   ┌──► LISTENING ──speech_final + EOT──► THINKING ──first audio──► SPEAKING
   │        ▲                               │                          │
   │        └───── caller resumes ──────────┘ (rollback, merge turns)  │
   │                                                                   │
   ├──────────────── last mark played (response complete) ◄────────────┤
   │                                                                   │
   └──── barge-in: clear audio, cancel LLM/TTS, truncate history ◄─────┘
```

- **THINKING → LISTENING (rollback):** if the caller keeps talking before any audio has played, the half-built reply is discarded, the user message is rolled back, and the next utterance is merged with it. This is skipped if a tool already ran (for example, a booking), so a side effect is never lost from history.
- **SPEAKING:** while the agent speaks, transcripts are evaluated as possible interruptions, not as new turns. Backchannels are counted and dropped.

## What the caller heard

Each sentence's audio is followed by a Twilio `mark`. Twilio echoes the mark when playback reaches it. On barge-in we know:
- `played`: sentences fully heard
- the current sentence's audio duration and when it started playing, which gives the fraction heard

`spoken_text()` rebuilds exactly that ("Dr. Mehta is free tomorrow. She has 4 PM and...") and stores it with an `[caller interrupted]` marker, so the model's next turn starts from reality. The truncation is computed **before** sending `clear`, because Twilio echoes pending marks after a clear.

## Data

- **In-memory** (default): zero setup. Good for development, tests and evals.
- **Postgres**: `appointments` has a partial unique index on `(doctor_id, start) WHERE status='booked'`. Two simultaneous calls can never double-book the same slot. The database enforces it, not application logic. Knowledge chunks live in `kb_chunks` with a pgvector column.
