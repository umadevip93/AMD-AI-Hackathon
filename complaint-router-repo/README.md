# SLA-Aware Complaint Classification & Routing Engine

**Team SoloAgent · AMD × TCS GenAI Hackathon**
Domain: Unemployment Insurance — Public Services (Tax & Benefits)
Challenge: Customer Complaint Classification & Routing Engine

Classifies incoming claimant complaints, prioritizes them, and routes each to the
correct team with an SLA-driven due date — running entirely on AMD GPUs, so no
claimant PII leaves the agency.

## Design in one line

The **LLM does classification only** (reading messy free text). **Prioritization is
deterministic, auditable code** (signal weights → score → P1–P4 band). This split is
the key choice for a public agency: routing is learned, but *why a case is urgent* is
transparent and tunable without re-prompting.

```
case stream → LLM classifier (Qwen2-7B / vLLM / ROCm)
            → signal detection (model ∪ rule backstops)
            → weighted scoring → priority band
            → SLA router (team base × priority) → priority queue
            → low-confidence cases → human review lane
```

## Accuracy: hybrid signal detection

A 7B model silently drops signals, and the priority score depends on them. The fix is
a **hybrid**: rule backstops (regex) can only *add* signals the model missed, never
remove the model's. Recall net without losing the model's nuance.

Reproduce on the 20-case labeled set in `tests/gold_cases.json`:

```bash
python -m tests.evaluate --rules-only   # offline, no GPU — scores the rule net alone
python -m tests.evaluate                # full hybrid eval (needs vLLM running)
```

The full run prints routing accuracy and an **ablation** (rules-only vs. model+rules)
so the hybrid's contribution is measured, not asserted.

## Confidence & human review

Each case gets a confidence score, and cases at or below the threshold route to a
**human-review lane** instead of auto-routing — the system knows when it doesn't know.

Confidence is measured against the rule layer, with one important rule: **the rules only
count as disagreement when they actually fired.** If the rules detect no signal for a case,
they abstain (regex blind spot) and confidence stays high — the model is trusted to catch
nuance the patterns can't see, so it isn't penalized for being right where the rules are
blind. When the rules *do* assert signals, confidence reflects how many of those the model
also found:

- Rules abstain (no signal matched) → confidence stays high → auto-route
- Model finds every signal the rules assert → high confidence → auto-route
- Model misses some of what the rules assert → confidence drops → human review
- A score sitting within 3 points of a band edge adds a small penalty (fragile priority)

This reserves the review lane for genuine conflict — the rules are confident a signal is
present but the model missed it — rather than flagging every case where one side simply
found more than the other.

## Run it

**1. Serve a model on the AMD GPU** (separate terminal):

```bash
sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'   # AMD recommends
docker pull rocm/vllm:rocm6.3.1_mi300_ubuntu22.04_py3.12_vllm_0.6.6
# inside the container:
vllm serve Qwen/Qwen2-7B-Instruct --port 8000 --gpu-memory-utilization 0.3
```

**2. Run a client** (client deps only — no GPU):

```bash
pip install -r requirements.txt
python cli.py                                        # terminal stream demo
# or the dashboard:
streamlit run dashboard.py --server.port 8501 --server.headless true \
    --server.enableCORS false --server.enableXsrfProtection false
```

Override the endpoint with `VLLM_URL` / `VLLM_MODEL` env vars if needed.

## Layout

```
complaint_router/
  engine.py      domain config, rules, prompt, scoring  (pure, offline-testable)
  client.py      vLLM call + full route()  (only networked part)
  __init__.py    public API
cli.py           terminal stream demo
dashboard.py     Streamlit UI (confidence + human-review + rule-rescue chips)
tests/
  gold_cases.json   20 labeled cases (team + signals)
  evaluate.py       routing accuracy + per-signal P/R/F1 + ablation
```

## Stack

vLLM on AMD ROCm · Qwen2-7B-Instruct (open weights) · Python · Streamlit · FastAPI-ready.
No external dataset; domain signal taxonomy + synthetic case stream.
