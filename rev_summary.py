#!/usr/bin/env python3
"""Print a compact text summary of results_deep/*.json that can be copied and pasted (no file upload needed).
Usage: python rev_summary.py [results_deep]      -> copy everything between the BEGIN and END lines."""
import json, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else "results_deep"
DROP = {"history", "values", "auprc_values", "contamination_values", "per_seed_per_fold"}
def slim(o):
    if isinstance(o, dict): return {k: slim(v) for k, v in o.items() if k not in DROP}
    if isinstance(o, list): return [slim(v) for v in o]
    if isinstance(o, float): return round(o, 4)
    return o
print("=====BEGIN DEEP RESULTS=====")
for s in ("check", "synth", "scen", "lam", "transfer", "loco", "sex"):
    p = os.path.join(d, s + ".json")
    if os.path.exists(p): print(f"##{s}## " + json.dumps(slim(json.load(open(p))), separators=(",", ":")))
    else: print(f"##{s}## MISSING")
print("=====END DEEP RESULTS=====")
