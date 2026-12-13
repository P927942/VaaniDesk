# Design decisions and trade-offs

**Own orchestrator instead of Pipecat or LiveKit Agents.**
Frameworks are excellent and faster to start with. Writing the orchestrator (about 500 lines) made turn-taking, cancellation and latency accounting explicit and testable. Those are exactly the parts that decide whether a voice agent feels natural. Providers still sit behind small interfaces (`StreamingSTT`, `StreamingTTS`, `LLMClient`, `AudioTransport`), so moving to a framework transport later is a contained change.

**Single-consumer event loop.**
All conversation state is mutated in one place, in event order. This costs a little throughput, which is negligible at phone-call event rates. In return there are no locks and no races between interruption, playback marks and response completion.

**One TTS context per sentence (not one per reply).**
Continuing a single context gives slightly smoother prosody across sentences. Separate contexts let us place an exact playback mark after every sentence and cancel precisely. That makes "history = what was heard" possible. Correctness of memory was chosen over a small prosody gain.

**Barge-in: two-stage (VAD then words), not VAD-only.**
VAD-only interrupts on coughs, background TV and "haan". Waiting for words costs about 150–300 ms of extra agent speech on a real interruption. Stop words ("wait", "ruko") and sustained speech short-circuit that delay. A final transcript with even one content word ("Tuesday") counts as a real turn.

**Heuristic end-of-turn by default, LLM optional.**
The bilingual heuristic adds 0 ms and catches the common failure: trailing off on a connector ("aur", "for", "ki"). The LLM classifier is more general but adds a network call to every turn. It runs under a hard timeout with fallback.

**Guardrails in code.**
"Always confirm before booking" in a prompt is a request, not a guarantee. State-changing tools are rejected unless `caller_confirmed=true` and the caller's last utterance is an affirmation. The rejection text goes back to the model, which recovers by asking for confirmation. Evals report any successful commit that skipped this (`unconfirmed_commits`, target 0).

**Text-level evals plus audio-level tests.**
Running the scenario suite through audio would make it slow, expensive and flaky, and would mix STT errors into agent-quality metrics. Agent behaviour is evaluated at the text level with an LLM caller. Audio-path behaviour (barge-in, rollback, latency bookkeeping, protocol handling) is covered by deterministic integration tests with fake providers, plus a real-provider load test.

**Database-enforced no double-booking.**
A partial unique index makes concurrent calls safe without application-level locking.

**Energy VAD as the default.**
It has zero heavy dependencies (Silero needs torch). It is adequate on clean phone audio and adapts to the noise floor. Silero is one config flag away for noisy environments.
