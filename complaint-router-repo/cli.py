#!/usr/bin/env python3
"""CLI stream demo for the complaint routing engine.

    vllm serve Qwen/Qwen2-7B-Instruct --port 8000 --gpu-memory-utilization 0.3
    python cli.py
"""
import time

from complaint_router import route, SIGNAL_WEIGHTS, PRIORITY, VLLM_URL

STREAM = [
    "Someone filed a claim with my SSN. I'm still employed and never applied.",
    "Where can I download my 1099-G for last year? Need it to file taxes.",
    "Three weeks, no payment. Rent is due tomorrow and I have nothing.",
    "Got a notice I was overpaid $4,200, repay in 30 days. I reported correctly.",
    "My claim was denied for work-search. I logged every application. I want to appeal.",
    "Just checking the status of my weekly certification from Monday.",
    "Benefits stopped with no explanation and my hearing is next week.",
    "As an employer I think my contribution rate was miscalculated this quarter.",
]


def main():
    queue = []
    print("Ingesting case stream from", VLLM_URL, "\n")
    for text in STREAM:
        t = route(text)
        queue.append(t)
        flag = "  HUMAN REVIEW" if t["review"] else ""
        added = (" +rules:" + ",".join(t.get("rule_added", []))) if t.get("rule_added") else ""
        print("  [%s] score %3d  conf %.2f%s  ->  %-26s due %s (%.2fd)" % (
            t["priority"], t["score"], t["confidence"], flag, t["team"], t["due"], t["sla_days"]))
        print("       %s" % t.get("summary", ""))
        print("       signals: %s%s\n" % (" ".join(t["signals"]) or "-", added))
        time.sleep(0.3)

    print("=" * 70, "\nPRIORITY QUEUE (review cases flagged):\n")
    for t in sorted(queue, key=lambda x: (-x["score"], x["sla_days"])):
        flag = "  REVIEW" if t["review"] else ""
        print("  %s  score %3d  conf %.2f  %-26s (due %s)%s" % (
            t["priority"], t["score"], t["confidence"], t["team"], t["due"], flag))


if __name__ == "__main__":
    main()
