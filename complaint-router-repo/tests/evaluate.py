"""Accuracy evaluation for the routing engine.

Computes:
  - Routing accuracy (team correct / total)
  - Per-signal precision, recall, F1 (micro-averaged across the signal set)
  - Ablation: rules-only vs. model+rules, to show the hybrid's contribution

Modes:
  python -m tests.evaluate              # full eval, needs vLLM running
  python -m tests.evaluate --rules-only # offline; no GPU, scores the rule net alone

Prints a table you can quote on the Details slide.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from complaint_router.engine import rule_signals, SIGNAL_WEIGHTS, assemble  # noqa: E402

GOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_cases.json")
ALL_SIGNALS = list(SIGNAL_WEIGHTS)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def signal_counts(pred_sets, gold_sets):
    """Micro counts over all signals across all cases."""
    tp = fp = fn = 0
    per = {s: [0, 0, 0] for s in ALL_SIGNALS}  # tp, fp, fn
    for pred, gold in zip(pred_sets, gold_sets):
        for s in ALL_SIGNALS:
            in_p, in_g = s in pred, s in gold
            if in_p and in_g:
                tp += 1; per[s][0] += 1
            elif in_p and not in_g:
                fp += 1; per[s][1] += 1
            elif not in_p and in_g:
                fn += 1; per[s][2] += 1
    return tp, fp, fn, per


def evaluate(rules_only=False, show_errors=False):
    cases = json.load(open(GOLD))["cases"]

    # Get model predictions only if we're doing the full eval
    classify = None
    if not rules_only:
        from complaint_router.client import classify as _classify
        classify = _classify

    gold_teams, pred_teams = [], []
    gold_sigs, pred_sigs_hybrid, pred_sigs_rules = [], [], []
    texts = []

    for c in cases:
        texts.append(c["text"])
        gold_teams.append(c["team"])
        gold_sigs.append(set(c["signals"]))
        rsig = rule_signals(c["text"])
        pred_sigs_rules.append(set(rsig))

        if rules_only:
            # No model: team can't be predicted; signals = rules only
            pred_teams.append(None)
            pred_sigs_hybrid.append(set(rsig))
        else:
            out = classify(c["text"])
            team = out.get("team", "General Inquiry & Access")
            msig = {s for s in out.get("signals", []) if s in SIGNAL_WEIGHTS}
            pred_teams.append(team)
            pred_sigs_hybrid.append(msig | rsig)  # hybrid = model ∪ rules

    # ── Routing accuracy ──
    routing = None
    if not rules_only:
        correct = sum(1 for p, g in zip(pred_teams, gold_teams) if p == g)
        routing = correct / len(cases)

    # ── Signal P/R/F: hybrid and rules-only side by side ──
    tp_h, fp_h, fn_h, per_h = signal_counts(pred_sigs_hybrid, gold_sigs)
    tp_r, fp_r, fn_r, _ = signal_counts(pred_sigs_rules, gold_sigs)

    print("\n" + "=" * 60)
    print(f"  ACCURACY REPORT  ·  {len(cases)} labeled cases")
    print("=" * 60)
    if routing is not None:
        print(f"  Routing accuracy (team correct):   {routing*100:5.1f}%  ({correct}/{len(cases)})")
    else:
        print("  Routing accuracy:  (skipped — rules-only mode, no model)")

    print("\n  Signal detection (micro-averaged P / R / F1):")
    p, r, f = prf(tp_h, fp_h, fn_h)
    label = "rules only" if rules_only else "model + rules (hybrid)"
    print(f"    {label:24s}  P {p*100:5.1f}  R {r*100:5.1f}  F1 {f*100:5.1f}")
    if not rules_only:
        pr, rr, fr = prf(tp_r, fp_r, fn_r)
        print(f"    {'rules only (ablation)':24s}  P {pr*100:5.1f}  R {rr*100:5.1f}  F1 {fr*100:5.1f}")

    print("\n  Per-signal recall (hybrid):")
    for s in ALL_SIGNALS:
        tp, fp, fn = per_h[s]
        _, rec, _ = prf(tp, fp, fn)
        support = tp + fn
        if support:
            print(f"    {s:18s}  recall {rec*100:5.1f}  (support {support})")
    print("=" * 60 + "\n")

    if show_errors:
        print("  ERROR ANALYSIS  (what to target for tuning)")
        print("  " + "-" * 56)
        # Signal errors: missed (in gold, not predicted) and false (predicted, not gold)
        print("\n  MISSED signals (gold had it, hybrid did not):")
        any_missed = False
        for txt, gs, ps in zip(texts, gold_sigs, pred_sigs_hybrid):
            missed = gs - ps
            if missed:
                any_missed = True
                print(f"    - missed {sorted(missed)}")
                print(f"        \"{txt[:70]}\"")
        if not any_missed:
            print("    (none)")

        print("\n  FALSE signals (hybrid added it, gold did not):")
        any_false = False
        for txt, gs, ps in zip(texts, gold_sigs, pred_sigs_hybrid):
            false = ps - gs
            if false:
                any_false = True
                print(f"    + false  {sorted(false)}")
                print(f"        \"{txt[:70]}\"")
        if not any_false:
            print("    (none)")

        if not rules_only:
            print("\n  ROUTING errors (wrong team):")
            any_route = False
            for txt, gt, pt in zip(texts, gold_teams, pred_teams):
                if gt != pt:
                    any_route = True
                    print(f"    gold={gt}  ->  got={pt}")
                    print(f"        \"{txt[:70]}\"")
            if not any_route:
                print("    (none)")
        print("\n" + "=" * 60 + "\n")

    return routing, prf(tp_h, fp_h, fn_h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules-only", action="store_true",
                    help="offline: score the rule backstop alone, no GPU needed")
    ap.add_argument("--show-errors", action="store_true",
                    help="print which cases missed/added which signals and mis-routed")
    args = ap.parse_args()
    evaluate(rules_only=args.rules_only, show_errors=args.show_errors)
