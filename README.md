# VaaniDesk: a real-time Hinglish voice AI receptionist

VaaniDesk answers phone calls for a clinic. It books, reschedules and cancels appointments, answers questions from a knowledge base, and hands the caller to a human when needed. It understands English, Hindi and Hinglish (code-switched) speech, replies in the caller's language, and lets the caller interrupt it mid-sentence.

> 🎥 **Demo:** _add your 60–90 s call recording here_. Show one booking, one interruption and one Hinglish exchange.

```
Caller ── PSTN ── Twilio ══ WebSocket (8 kHz μ-law) ══ VaaniDesk ── Deepgram (streaming STT)
                                                          │      ── GPT-4o-mini or Gemini (tools + RAG)
                                                          │      ── Cartesia Sonic (streaming TTS)
                                                          └───── Postgres + pgvector · Prometheus
```

## Highlights

| | What | Where |
|---|---|---|
| ⚡ | **Streaming end to end.** STT, LLM and TTS overlap, and the first sentence is spoken while the rest is still being generated | `pipeline/orchestrator.py`, `llm/sentence_chunker.py` |
| ✋ | **Barge-in that ignores backchannels.** Stop words, coughs, and "haan / okay / uh-huh" are each handled differently | `turn/barge_in.py` |
| 🧠 | **Memory matches what was heard.** After an interruption, history is cut to the audio that actually played (Twilio playback marks) | `llm/context.py`, `pipeline/session.py` |
| ⏱️ | **Semantic end-of-turn detection.** It waits longer when the caller trails off ("book for... umm") | `turn/semantic_eot.py` |
| 🛠️ | **Agentic tool use.** Availability, booking, rescheduling, cancelling, RAG search, transfer, hang-up | `agent/` |
| 🛡️ | **Guardrails in code, not only the prompt.** A booking is rejected unless the caller's last words were a confirmation | `agent/guardrails.py` |
| 🗣️ | **Hinglish.** Multilingual STT, per-sentence TTS language selection, and a bilingual turn-taking lexicon | `speech/`, `turn/` |
| 📊 | **Measured by default.** Per-stage latency, cost per call, Prometheus metrics, and a JSON trace for every call | `observability/` |
| ✅ | **Evals.** 160+ simulated-caller scenarios, deterministic scorers, and an optional LLM judge | `evals/` |
| 🧪 | **88 offline tests**, covering the full pipeline with fake providers and protocol-level provider mocks | `tests/` |

## Results

> Fill these tables from your own runs: `make report` (real calls) and `make eval-full` (evals). Never publish numbers you have not measured.

**Latency** (server-side, caller's speech end → first reply audio byte; see [docs/latency.md](docs/latency.md))

| Stage | p50 (ms) | p95 (ms) |
|---|---|---|
| Endpointing (STT) | – | – |
| End-of-turn wait | – | – |
| LLM time to first token | – | – |
| First speakable chunk | – | – |
| TTS time to first byte | – | – |
| **Voice-to-voice** | **–** | **–** |

**Evals** (`make eval-full`)

| Metric | Value |
|---|---|
| Task success (all scenarios) | – |
| Task success, Hinglish only | – |
| Tool-constraint accuracy | – |
| Unconfirmed bookings (must be 0) | – |
| Avg words per agent turn | – |

**Scale and cost:** _N concurrent calls at p95 X ms_ (`make loadtest`) · _₹X / minute_ (from call traces)

## Quickstart

```bash
git clone <your-repo> && cd vaanidesk
python -m venv .venv && source .venv/bin/activate
make dev                       # install with dev + mic client extras
cp .env.example .env           # LLM key (OpenAI or Gemini via LLM_PROVIDER), DEEPGRAM, CARTESIA; Cartesia voice id in configs/settings.yaml
make test                      # 88 tests, fully offline
make ingest                    # build the knowledge-base index
make run                       # server on :8000
```

**Talk to it without a phone number** (wear headphones):

```bash
make client
```

`scripts/local_mic_client.py` speaks the exact Twilio Media Streams protocol, so the server handles it exactly as it would a real call.

**Real phone calls:**
1. `make tunnel` (ngrok), then set `PUBLIC_HOST` in `.env` to the ngrok domain.
2. In the Twilio console, under Phone Number → Voice → "A call comes in", set the Webhook to `https://<PUBLIC_HOST>/voice` (HTTP POST).
3. Call your Twilio number.

**Docker (with Postgres + pgvector):**
```bash
make docker-up
docker compose exec app python scripts/ingest_kb.py --postgres
make monitoring          # optional: Prometheus :9090, Grafana :3000
```

## How a turn works

```mermaid
sequenceDiagram
    participant C as Caller
    participant T as Twilio
    participant O as Orchestrator
    participant S as Deepgram
    participant L as LLM + tools
    participant V as Cartesia
    C->>T: speech
    T->>O: 20 ms μ-law frames
    O->>S: PCM stream
    Note over O: local VAD → speech start/end
    S-->>O: interim / final / speech_final
    Note over O: semantic end-of-turn check
    O->>L: history + tools (streaming)
    L-->>O: tokens (or tool calls → filler phrase)
    Note over O: sentence chunker
    O->>V: first sentence
    V-->>O: μ-law audio chunks
    O->>T: audio + playback mark per sentence
    T-->>O: mark echoed when played
    C->>T: "wait, actually Saturday"
    O->>T: clear (stop audio)
    Note over O: cancel LLM + TTS, truncate history to heard text
```

More detail: [docs/architecture.md](docs/architecture.md) · [docs/latency.md](docs/latency.md) · [docs/design_decisions.md](docs/design_decisions.md)

## Evals

```bash
make eval            # 12 hand-written scenarios
make eval-full       # + 150 generated (goal × persona × language), with LLM judge
```

An LLM plays the caller, with a persona (hurried, elderly, talkative), a goal, and English or Hinglish. It talks to the **real** agent, using the same prompt, tools and guardrails, against an in-memory database with a frozen clock. Scoring checks the **end state** (was the right appointment booked, moved or cancelled), tool usage, policy (no unconfirmed bookings), brevity, and LLM time to first token. Reports are written to `evals/reports/`.

## Project layout

```
src/vaanidesk/
  transport/      Twilio Media Streams, μ-law codec (pure numpy; audioop is gone in 3.13)
  speech/         VAD (energy / Silero), Deepgram STT, Cartesia TTS: all behind interfaces
  turn/           end-of-turn detection, barge-in, utterance buffering
  llm/            streaming client, sentence chunker, history management
  agent/          agent loop, tools, guardrails, prompts, handoff
  rag/            chunking, embeddings, in-memory / pgvector retrieval
  pipeline/       events, per-response state, the orchestrator
  observability/  latency breakdown, Prometheus metrics, cost model, call traces
  db/             appointment repository (in-memory / Postgres with a no-double-booking index)
evals/            simulator, scenarios, scorers, judge, runner
loadtest/         N concurrent synthetic Twilio calls
scripts/          ingest, mic client, latency report, DB seed
tests/            unit + integration (fake providers, mock provider servers)
```

## Configuration

Secrets go in `.env`. Everything tunable (models, VAD thresholds, barge-in sensitivity, end-of-turn waits, prices) is in `configs/settings.yaml`. The clinic itself (doctors, hours, fees) is in `configs/business/clinic.yaml`, so you can point it at a different business without changing code.

## Limitations and next steps

- Latency is measured at the server. Telephony network and jitter buffer add about 100–200 ms that cannot be observed here.
- The energy VAD is the default because it has zero dependencies. Silero (`VAD_BACKEND=silero`, `pip install -e ".[vad]"`) is more robust to noise.
- Echo from speakerphone callers can trigger barge-in. Production systems add acoustic echo cancellation at the edge.
- Next: Marathi support, outbound reminder calls, a WebRTC browser client, and speculative LLM calls on interim transcripts.
