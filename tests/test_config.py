from app.config import load_config


def test_default_profile_loads():
    cfg = load_config("default")
    assert cfg.asr.provider == "whisper"
    assert cfg.tts.voice == "en-US-AriaNeural"


def test_endpointing_context_lookup():
    cfg = load_config("default")
    numeric = cfg.asr.endpointing_for("numeric")
    yes_no = cfg.asr.endpointing_for("yes_no")
    assert numeric.silence_timeout_ms > yes_no.silence_timeout_ms


def test_noisy_ivr_profile_has_stricter_vad():
    default = load_config("default")
    noisy = load_config("noisy_ivr")
    assert noisy.asr.vad.aggressiveness >= default.asr.vad.aggressiveness
    assert noisy.asr.endpointing_for("default").silence_timeout_ms > default.asr.endpointing_for("default").silence_timeout_ms


def test_hardship_profile_slows_prosody():
    default = load_config("default")
    hardship = load_config("empathetic_hardship")
    d = default.tts.prosody_for("empathetic_disclosure")
    h = hardship.tts.prosody_for("empathetic_disclosure")
    assert int(h.rate.rstrip("%")) < int(d.rate.rstrip("%"))


def test_unknown_context_falls_back_to_neutral():
    cfg = load_config("default")
    prosody = cfg.tts.prosody_for("nonexistent_context")
    assert prosody == cfg.tts.prosody["neutral"]
