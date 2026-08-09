# CollectAI — a voice collections assistant with deep ASR/TTS configuration

A Python conversational-AI service modeling a bank collections call: identity
verification, balance disclosure, settlement negotiation, hardship handling,
FAQ (via RAG), and escalation — with configurable ASR endpointing/VAD and
TTS prosody per dialogue state, LLM guardrails against hallucinated numbers,
and a CRM integration seam with bot-performance metrics.

Built as a portfolio project mapping directly onto a Forward Deployed AI
Engineer role: Python, LLM architecture, **ASR/TTS deep configuration**, RAG,
and deployment/integration ownership.

## Why this project, not a generic chatbot

Most chatbot demos stop at "call an LLM API." The parts that actually
differentiate a production voice bot — and the parts this project focuses
on — are the ones that don't show up in a prompt:

- **ASR endpointing** isn't one global timeout. A yes/no answer should end
  fast; a spoken-out-loud account number needs more patience. See
  [`app/config.py`](app/config.py)'s `ASRConfig.endpointing` (per-context
  profiles) and [`app/dialogue/states.py`](app/dialogue/states.py) (which
  dialogue state maps to which endpointing context).
- **VAD thresholds** trade false-cutoffs against false barge-ins, and the
  right tradeoff changes with line quality — compare
  [`configs/default.yaml`](configs/default.yaml) vs
  [`configs/noisy_ivr.yaml`](configs/noisy_ivr.yaml).
- **TTS prosody** should shift with context: slower and lower-pitched for
  disclosing a debt, measured for reading out numbers, unhurried even for
  "urgent" reminders in a hardship profile. See `TTSConfig.prosody` in
  [`app/config.py`](app/config.py) and
  [`configs/empathetic_hardship.yaml`](configs/empathetic_hardship.yaml).
- **The LLM is one step in a pipeline, not the whole system.** Every
  generated turn passes through a guardrail
  ([`app/llm/guardrails.py`](app/llm/guardrails.py)) that extracts every
  dollar figure/percentage the model said and checks it against the real
  account record + retrieved policy text — an invented number never reaches
  the caller, it falls back to a safe templated response instead.

## Architecture

```
CRM/Dialer  →  FastAPI (app/main.py)  →  CallSession (app/integration/session.py)
                                              │
                     ┌────────────┬───────────┼────────────┬─────────────┐
                     ▼            ▼            ▼            ▼             ▼
                   ASR          VAD/       Dialogue        RAG          TTS
              (Whisper/mock) Endpointing  StateMachine  (TF-IDF/       (edge-tts/
                             (app/asr/    (app/dialogue/  Chroma)        mock)
                              vad.py)      state_machine)  │
                                              │             │
                                              ▼             ▼
                                          LLM Orchestrator (app/llm/orchestrator.py)
                                          per-state prompt template + few-shot
                                          examples (app/llm/prompts/templates.py)
                                              │
                                              ▼
                                        Guardrail check (app/llm/guardrails.py)
                                        pass → speak it   fail → safe fallback
                                              │
                                              ▼
                                     Metrics logger (app/metrics/)
                                     → GET /metrics dashboard
```

Every provider (ASR, TTS, LLM, retriever) sits behind a small interface
(`app/*/base.py`) with a factory (`get_x_provider(config)`). Swapping Whisper
for Deepgram, or edge-tts for Azure/ElevenLabs, or Claude for another model,
is a config change — dialogue, RAG, and guardrail code never import a vendor
SDK directly.

## Project layout

```
app/
  config.py              Pydantic config schema: ASR endpointing/VAD, TTS prosody, LLM, RAG
  asr/                    ASR provider interface + Whisper backend + VAD/endpointing engine
  tts/                    TTS provider interface + edge-tts backend with prosody control
  llm/                    LLM provider interface + Claude backend + mock (offline) backend
    prompts/templates.py  Per-state "training data templates": instruction + few-shot examples
    guardrails.py         Numeric hallucination check against account facts + retrieved text
    orchestrator.py       Wires template -> LLM call -> guardrail -> fallback
  dialogue/
    states.py             Dialogue states + per-state ASR/TTS/RAG context metadata
    state_machine.py       Call orchestration: state transitions + turn generation
    account.py             Mock bank/CRM account records + settlement-band policy logic
  rag/
    corpus/                 Banking policy docs (hardship, settlement, fees, FAQ)
    chunking.py              Heading/Q&A-aware markdown chunker
    tfidf_retriever.py        Default retriever (scikit-learn, zero downloads)
    chroma_retriever.py       Production-style vector-DB retriever (swap via config)
  integration/
    session.py               CallSession: ties ASR/dialogue/TTS/metrics together per call
    crm_webhook.py            Simulated bank CRM/dialer integration boundary
  metrics/
    logger.py                 Structured JSONL call/turn logging
    dashboard.py               Aggregates into containment rate, latency, guardrail trips
  main.py                    FastAPI app: CRM trigger, per-turn REST, audio-streaming WS, /metrics
configs/
  default.yaml, noisy_ivr.yaml, empathetic_hardship.yaml   Named tuning profiles
scripts/demo_call.py        End-to-end simulated call from the terminal (no mic needed)
tests/                      24 tests covering endpointing math, guardrails, RAG, dialogue transitions
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
copy .env.example .env            # then set ANTHROPIC_API_KEY (optional, see below)
```

No API key? The system still runs completely offline: `scripts/demo_call.py`
and the `/crm/trigger-call` endpoint automatically fall back to a
deterministic mock LLM (`app/llm/mock_llm.py`) that still exercises RAG
retrieval, guardrails, dialogue transitions, and real TTS synthesis — the
mock backend exists specifically so the whole pipeline is demoable and
testable with zero network/API dependency, not as a shortcut around the
real integration (see `app/llm/claude_llm.py` for that).

## Running the demo

```bash
python scripts/demo_call.py --account ACC-10293 --profile default --script negotiate
python scripts/demo_call.py --account ACC-55010 --profile empathetic_hardship --script hardship
python scripts/demo_call.py --account ACC-88213 --profile default --script faq
python scripts/demo_call.py --account ACC-10293 --profile default --script escalate
```

Each run prints, per turn: dialogue state, the ASR endpointing profile and
TTS prosody profile that would be active, the generated response, whether
the guardrail passed, and writes real synthesized speech to `logs/audio/`.

## Running the API

```bash
uvicorn app.main:app --reload
```

- `POST /crm/trigger-call` — simulated dialer starts a call for an account
- `POST /calls/{call_id}/turn` — send a customer utterance (text), get the reply
- `WS /calls/{call_id}/stream` — send recorded audio, get transcript + reply audio back
- `POST /calls/{call_id}/end` — closes the call, posts a disposition back to the CRM stub
- `GET /metrics` — bot performance dashboard (containment rate, per-stage latency, guardrail trip rate)

## Tests

```bash
pytest
```

24 tests, no network/API key required (VAD/endpointing math uses synthetic
audio, dialogue tests force the mock LLM, RAG tests use the default TF-IDF
retriever).

## Design decisions worth discussing

- **Endpointing/prosody are keyed by dialogue state, not global.** A static
  timeout or voice setting is the "just setting the language" version of
  this; contextual tuning is what the JD explicitly asks for.
- **Guardrails are mechanical, not just prompted.** The prompt instructs the
  model not to invent numbers, but the system doesn't trust that — it
  regex-extracts every number the model said and cross-checks it against an
  allow-list built from account data + retrieved policy text before it's
  ever spoken.
- **Retrieval is topic-boosted by dialogue state**, not pure similarity
  search — when the state machine is in the hardship state, hardship/fee
  policy docs are boosted in ranking, modeling how a real system would gate
  retrieval by where the conversation actually is.
- **Everything is provider-agnostic by construction.** ASR/TTS/LLM/RAG each
  have a tiny interface + factory; the demo uses free/local defaults
  (Whisper, edge-tts, TF-IDF, optional mock) specifically so the whole thing
  runs without paid API access, while `configs/*.yaml` shows how a real
  deployment would point at Deepgram/Azure/Chroma instead.
