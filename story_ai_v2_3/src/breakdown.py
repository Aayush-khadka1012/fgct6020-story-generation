"""Violation-type counts per condition + planner statistics for D. Usage: python src/breakdown.py results_v2_3"""
import csv, json, os, sys, collections
rd = os.path.join(os.path.dirname(__file__), "..", sys.argv[1] if len(sys.argv) > 1 else "results_v2_3")
rows = list(csv.DictReader(open(os.path.join(rd, "metrics.csv"), encoding="utf-8-sig")))
types = ["once_upon","western_name","truncated","too_short","too_long","forbidden_word","low_coverage","moral_ending"]
conds = list(dict.fromkeys(r["condition"] for r in rows)); out = []
print("Stories with each violation (count per condition):")
print(f'{"condition":20}' + "".join(f"{t[:11]:>12}" for t in types) + f'{"n":>5}')
for c in conds:
    sub = [r for r in rows if r["condition"] == c]; cnt = collections.Counter()
    for r in sub: cnt.update(v for v in r["violations"].split(";") if v)
    line = [c] + [cnt[t] for t in types] + [len(sub)]; out.append(line)
    print(f'{c:20}' + "".join(f"{cnt[t]:>12}" for t in types) + f'{len(sub):>5}')
outs = [json.loads(l) for l in open(os.path.join(rd, "outputs.jsonl"), encoding="utf-8") if l.strip()]
d = [o for o in outs if o["condition"] == "D_plan_and_check"]
if d:
    valid = sum(o["plan_valid"] for o in d); reasons = collections.Counter(t["result"] for o in d for t in o["plan_tries"])
    print(f"\nCondition D planner: {valid}/{len(d)} stories got a valid plan")
    print("  results of all planner tries:", dict(reasons))
    print("  mean planner tries per story:", round(sum(len(o['plan_tries']) for o in d)/len(d), 2))
    out += [[], ["D plan_valid", valid, len(d)], ["D planner tries", dict(reasons)]]
with open(os.path.join(rd, "breakdown.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["condition"] + types + ["n"]); w.writerows(out)
print("\nSaved", os.path.abspath(os.path.join(rd, "breakdown.csv")))
