"""Core complaint-routing engine for Unemployment Insurance.

Single source of truth imported by the CLI, the Streamlit dashboard, and the
test harness. The LLM does classification; deterministic code (rules + scoring)
decides priority. Design: rules can only ADD signals the model missed, never
remove them — recall net without losing the model's judgment.
"""
import json
import re
from datetime import datetime, timedelta

# ───────────────────────── Domain configuration ─────────────────────────
TEAMS = {
    "Payments & Disbursement":     {"sla_days": 2, "color": "#2563eb"},
    "Eligibility & Determination": {"sla_days": 5, "color": "#7c3aed"},
    "Fraud & Integrity":           {"sla_days": 1, "color": "#dc2626"},
    "Overpayment & Recovery":      {"sla_days": 5, "color": "#d97706"},
    "Appeals & Adjudication":      {"sla_days": 7, "color": "#0891b2"},
    "Tax & Employer Accounts":     {"sla_days": 5, "color": "#059669"},
    "General Inquiry & Access":    {"sla_days": 3, "color": "#64748b"},
}

PRIORITY = {
    "P1": {"name": "Critical", "mult": 0.25, "color": "#dc2626"},
    "P2": {"name": "High",     "mult": 0.5,  "color": "#d97706"},
    "P3": {"name": "Standard", "mult": 1.0,  "color": "#2563eb"},
    "P4": {"name": "Low",      "mult": 1.5,  "color": "#64748b"},
}

# Prioritization logic (NOT the model): signal -> weight. Owned by domain experts.
SIGNAL_WEIGHTS = {
    "identity_fraud":    50,
    "acute_hardship":    35,
    "payment_blocked":   25,
    "deadline_pressure": 20,
    "benefits_stopped":  18,
    "dispute":           10,
    "document_request":  -8,
    "status_check":      -8,
}

BAND_THRESHOLDS = [("P1", 45), ("P2", 22), ("P3", 6)]  # else P4


def band(score):
    for name, thresh in BAND_THRESHOLDS:
        if score >= thresh:
            return name
    return "P4"


# ───────────────────────── Rule backstops (recall net) ─────────────────────────
RULES = [
    ("identity_fraud",    r"\b(ssn|social security|identity theft|stole|stolen|didn'?t (apply|file)|never (applied|filed)|someone (else )?(filed|used))\b"),
    ("acute_hardship",    r"\b(evict|homeless|can'?t afford|no (money|food|funds)|rent is due|nothing in (the|my) account|about to lose)\b"),
    ("payment_blocked",   r"\b(no payment|not (been )?paid|haven'?t (been )?paid|hasn'?t (been )?paid|not paid in|missing payment|payment (delayed|late|stopped)|waiting .* (payment|deposit)|garnish|\$\s?\d)\b"),
    ("deadline_pressure", r"\b(\d+\s*(day|week)s?|within \d+|by (tomorrow|monday|friday|\w+day)|deadline|hearing (is )?(next|this)|due (date|tomorrow)|repay (in|within))\b"),
    ("benefits_stopped",  r"\b(benefits? (were |was |got )?(stopped|cut|ended|suspended|terminated)|stopped (paying|my benefits)|claim (closed|denied)|cut off)\b"),
    ("dispute",           r"\b(dispute|disagree|appeal|wrong|incorrect|error|mistake|i reported (correctly|everything)|overpa(id|yment))\b"),
    ("document_request",  r"\b(1099|download|copy of|where (can|do) i (get|find)|need .* (form|document|statement))\b"),
    ("status_check",      r"\b(status|checking on|update on|where is my|how long|when will)\b"),
]


def rule_signals(text):
    """Signals the text clearly contains, by deterministic pattern match."""
    t = text.lower()
    return {sig for sig, pat in RULES if re.search(pat, t)}


# ───────────────────────── LLM classification prompt ─────────────────────────
SYSTEM_PROMPT = (
    "You triage cases for a U.S. state Unemployment Insurance agency. "
    "Return ONLY JSON, no markdown. "
    "Route to exactly one team: " + ", ".join(TEAMS) + ". "
    "Detect ALL signals truly present (a case often has several). Apply each signal "
    "by its definition below; do NOT add a signal that does not clearly apply.\n"
    "Signal definitions:\n"
    "- identity_fraud: someone else used the person's identity/SSN, or a claim/account change they did not make.\n"
    "- acute_hardship: concrete severe hardship now (eviction, no food/money, medical emergency).\n"
    "- payment_blocked: money the person is owed is not reaching them (missing, late, partial, wrong amount, misdirected deposit).\n"
    "- deadline_pressure: a real time limit (a stated number of days, a 'by <date>', an upcoming hearing, 'today'/'tomorrow').\n"
    "- benefits_stopped: their benefits were stopped, suspended, halted, or cut off.\n"
    "- dispute: the person disagrees with a decision/amount/charge or asserts it is wrong, miscalculated, incorrect, or unfair — even if phrased politely or as a question ('I'd like an explanation of why...', 'why am I being told...').\n"
    "- document_request: ONLY when they ask to obtain a specific document/form/copy (1099-G, statement, form). NOT for general questions.\n"
    "- status_check: ONLY when they ask the state of a specific pending item ('did my certification go through', 'where is my claim'). NOT for how-to questions, eligibility questions, disputes, or requests to change settings.\n"
    "Do NOT emit status_check or document_request just because the message is a question. Most questions have neither. "
    "If a message merely asks how to do something (update address, change payment method, unlock account, report a new job), emit NO signal unless one of the definitions above truly applies.\n"
    'Schema: {"team": exact team, "category": "2-3 words", '
    '"sentiment": "calm|frustrated|distressed", "signals": [keys], '
    '"summary": "one sentence", "rationale": "why this team"}'
)

FEWSHOT = [
    {"role": "user", "content": "Got a notice I was overpaid $4,200, repay in 30 days. I reported everything correctly."},
    {"role": "assistant", "content": json.dumps({
        "team": "Overpayment & Recovery", "category": "overpayment dispute",
        "sentiment": "frustrated", "signals": ["payment_blocked", "deadline_pressure", "dispute"],
        "summary": "Claimant disputes a $4,200 overpayment with a 30-day deadline.",
        "rationale": "Overpayment recovery owns repayment notices and waiver disputes."})},
    # dispute phrased as a calm question -> still a dispute, no status_check
    {"role": "user", "content": "Our employer tax rate went up and I want to understand how that number was determined."},
    {"role": "assistant", "content": json.dumps({
        "team": "Tax & Employer Accounts", "category": "rate dispute",
        "sentiment": "calm", "signals": ["dispute"],
        "summary": "Employer questions how their increased SUTA rate was calculated.",
        "rationale": "Tax & employer accounts owns contribution-rate questions."})},
    # plain how-to question -> NO signals (anchors against status_check over-firing)
    {"role": "user", "content": "How do I switch my benefits from a debit card over to my bank account?"},
    {"role": "assistant", "content": json.dumps({
        "team": "General Inquiry & Access", "category": "account settings",
        "sentiment": "calm", "signals": [],
        "summary": "Claimant asks how to change their payment method.",
        "rationale": "General inquiry handles account and access settings."})},
    # wage/eligibility dispute -> dispute only, NOT status_check (anchors against over-fire)
    {"role": "user", "content": "Some of my prior wages were left off, so my weekly benefit was set lower than it should be."},
    {"role": "assistant", "content": json.dumps({
        "team": "Eligibility & Determination", "category": "wage dispute",
        "sentiment": "frustrated", "signals": ["dispute"],
        "summary": "Claimant says missing out-of-state wages reduced their benefit amount.",
        "rationale": "Eligibility & determination owns wage and monetary-determination disputes."})},
    # multi-signal hardship -> all three fire together (anchors against dropping signals)
    {"role": "user", "content": "They cut off my benefits and now I can't make rent due Friday. Please help fast."},
    {"role": "assistant", "content": json.dumps({
        "team": "Payments & Disbursement", "category": "urgent stoppage",
        "sentiment": "distressed", "signals": ["benefits_stopped", "acute_hardship", "deadline_pressure"],
        "summary": "Claimant's benefits were cut off and rent is due Friday.",
        "rationale": "Payments owns benefit stoppage; severity and deadline make it urgent."})},
]

GUIDED_JSON = {
    "type": "object",
    "properties": {
        "team": {"type": "string", "enum": list(TEAMS)},
        "category": {"type": "string"},
        "sentiment": {"type": "string", "enum": ["calm", "frustrated", "distressed"]},
        "signals": {"type": "array", "items": {"type": "string", "enum": list(SIGNAL_WEIGHTS)}},
        "summary": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["team", "category", "sentiment", "signals", "summary", "rationale"],
}


# ───────────────────────── Confidence + human review ─────────────────────────
REVIEW_THRESHOLD = 0.5
_BORDERLINE = {t for _, t in BAND_THRESHOLDS}


def confidence(model_sigs, rule_sigs, score):
    """Confidence that the routing is unambiguous.

    Disagreement only counts as uncertainty when the rules actually fired:
    if the rules detect nothing, they have no opinion (regex blind spot) and
    must not drag confidence down — otherwise the model gets punished for
    correctly catching nuance the patterns can't see. Agreement is measured
    only over signals the rules claim; a band-edge score adds a small penalty.
    """
    m, r = set(model_sigs), set(rule_sigs)
    if not r:
        agreement = 1.0  # rules abstain -> trust the model
    else:
        # of the signals the rules assert, how many did the model also find?
        agreement = len(m & r) / len(r)
    near_edge = any(abs(score - b) <= 3 for b in _BORDERLINE)
    return round(max(0.0, min(1.0, agreement - (0.15 if near_edge else 0))), 2)


# ───────────────────────── Routing pipeline ─────────────────────────
def score_signals(signals):
    return sum(SIGNAL_WEIGHTS[s] for s in signals if s in SIGNAL_WEIGHTS)


def assemble(text, team, model_sigs, extra=None):
    """Combine model + rule signals, score, band, SLA, confidence. Pure function —
    no network — so tests can exercise it directly with a mocked classifier."""
    model_sigs = [s for s in model_sigs if s in SIGNAL_WEIGHTS]
    rsig = rule_signals(text)
    final = sorted(set(model_sigs) | rsig, key=lambda s: -SIGNAL_WEIGHTS[s])
    score = score_signals(final)
    p = band(score)
    conf = confidence(model_sigs, rsig, score)
    sla = round(TEAMS.get(team, {"sla_days": 3})["sla_days"] * PRIORITY[p]["mult"], 2)
    due = (datetime.now() + timedelta(days=sla)).strftime("%b %d")
    result = {
        "text": text, "team": team, "signals": final, "model_signals": model_sigs,
        "rule_added": sorted(rsig - set(model_sigs)), "score": score, "priority": p,
        "sla_days": sla, "due": due, "confidence": conf, "review": conf <= REVIEW_THRESHOLD,
    }
    if extra:
        result.update(extra)
    return result
