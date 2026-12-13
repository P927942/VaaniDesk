import pytest

from vaanidesk.config import BargeInCfg, TurnCfg
from vaanidesk.pipeline.events import VADKind
from vaanidesk.speech.vad import VADStateMachine
from vaanidesk.turn.barge_in import BargeInDetector
from vaanidesk.turn.endpointing import UtteranceBuffer
from vaanidesk.turn.semantic_eot import EndOfTurnDetector


# ---------------- barge-in
@pytest.fixture
def barge():
    d = BargeInDetector(BargeInCfg(min_speech_ms=250, confirm_words=2, force_after_ms=900))
    d.on_speech_start(0.0)
    return d


def test_short_noise_ignored(barge):
    assert not barge.check(100, "").interrupt


@pytest.mark.parametrize("text", ["haan", "okay", "hmm ji", "theek hai", "हाँ जी", "uh-huh"])
def test_backchannels_do_not_interrupt(barge, text):
    d = barge.check(400, text, is_final=True)
    assert not d.interrupt and d.reason == "backchannel"


@pytest.mark.parametrize("text", ["wait", "ruko", "no no"])
def test_stop_words_interrupt(barge, text):
    assert barge.check(300, text).interrupt


def test_real_words_interrupt(barge):
    assert barge.check(400, "actually make it Tuesday").interrupt


def test_single_final_content_word_interrupts(barge):
    assert not barge.check(400, "Tuesday").interrupt
    assert barge.check(400, "Tuesday", is_final=True).interrupt


def test_sustained_speech_without_transcript(barge):
    assert not barge.check(600, "").interrupt
    assert barge.check(950, "").interrupt


def test_inactive_detector_never_interrupts():
    d = BargeInDetector(BargeInCfg())
    assert not d.check(5000, "stop stop").interrupt


# ---------------- semantic end of turn
@pytest.fixture
def eot():
    return EndOfTurnDetector(TurnCfg(complete_wait_ms=50, incomplete_wait_ms=900))


@pytest.mark.parametrize("text", [
    "I want to book an appointment for", "kal shaam ko aur", "mujhe dermatologist ke", "umm so", "my name is,",
])
def test_incomplete(eot, text):
    assert eot.heuristic(text) is False


@pytest.mark.parametrize("text", [
    "I want to book an appointment.", "kal shaam 5 baje", "yes please", "मुझे कल का appointment चाहिए।",
])
def test_complete(eot, text):
    assert eot.heuristic(text) is True


async def test_eot_wait_times(eot):
    assert (await eot.evaluate("book for")).wait_ms == 900
    assert (await eot.evaluate("book for Tuesday.")).wait_ms == 50


async def test_llm_eot_falls_back_on_timeout():
    class SlowLLM:
        class chat:
            class completions:
                @staticmethod
                async def create(**kw):
                    import asyncio
                    await asyncio.sleep(1)

    d = EndOfTurnDetector(TurnCfg(eot_mode="llm", llm_eot_timeout_ms=20), SlowLLM(), "{text}", "m")
    res = await d.evaluate("book for")
    assert res.source == "heuristic" and not res.complete


# ---------------- VAD hysteresis
def test_vad_state_machine_hysteresis_and_backdating():
    sm = VADStateMachine(start_ms=60, stop_ms=100)
    ts, events = 0.0, []
    pattern = [False] * 5 + [True] * 10 + [False, True] + [False] * 8
    for speech in pattern:
        ts += 20
        ev = sm.update(speech, 20, ts)
        if ev:
            events.append(ev)
    assert [e.kind for e in events] == [VADKind.SPEECH_START, VADKind.SPEECH_END]
    assert events[0].ts == 100  # onset back-dated to the start of the first speech frame
    assert events[1].ts == 340  # end back-dated to when the final silence began (not when it was detected)


def test_utterance_buffer_merges_segments():
    b = UtteranceBuffer()
    b.add_interim("I want")
    b.add_final("I want to book", "en")
    b.add_final("for tomorrow")
    assert b.text == "I want to book for tomorrow"
    assert b.take() == "I want to book for tomorrow" and not b.has_content()
    b.restore("hello")
    assert b.text == "hello"
