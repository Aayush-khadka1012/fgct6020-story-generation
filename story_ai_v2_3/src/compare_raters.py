"""Compare your ratings with the AI rater on the SAME stories.
Usage: python src/compare_raters.py results_v2_3 ai_ratings.csv"""
import csv, math, os, statistics, sys
rd = os.path.join(os.path.dirname(__file__), "..", sys.argv[1] if len(sys.argv) > 1 else "results_v2_3")
ai_name = sys.argv[2] if len(sys.argv) > 2 else "ai_ratings.csv"
ai_path = ai_name if os.path.exists(ai_name) else os.path.join(rd, ai_name)
cols = ["coherence_1to5","premise_fidelity_1to5","originality_1to5","narrative_structure_1to5","cultural_fit_1to5"]
rd_csv = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
key = {r["id"]: r["condition"] for r in rd_csv(os.path.join(rd, "ratings_key.csv"))}
def load(path):
    out = {}
    for r in rd_csv(path):
        try: out[r["id"]] = [float(r[c]) for c in cols]
        except (ValueError, KeyError): pass
    return out
hum, ai = load(os.path.join(rd, "human_rating_sheet.csv")), load(ai_path)
ids = sorted(set(hum) & set(ai), key=int)
if not ids: print("No stories rated by both."); raise SystemExit
def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = math.sqrt(sum((a-mx)**2 for a in x)); sy = math.sqrt(sum((b-my)**2 for b in y))
    return sum((a-mx)*(b-my) for a, b in zip(x, y))/(sx*sy) if sx and sy else float("nan")
rows = [["criterion","n","human_mean","ai_mean","mean_abs_diff","exact_%","within1_%"]]
for k, c in enumerate(cols):
    h = [hum[i][k] for i in ids]; a = [ai[i][k] for i in ids]; d = [abs(x-y) for x, y in zip(h, a)]
    rows.append([c, len(ids), round(statistics.mean(h),2), round(statistics.mean(a),2), round(statistics.mean(d),2),
                 round(100*sum(x==0 for x in d)/len(d)), round(100*sum(x<=1 for x in d)/len(d))])
ho = [statistics.mean(hum[i]) for i in ids]; ao = [statistics.mean(ai[i]) for i in ids]
print(f"Stories rated by both: {len(ids)}\n"); [print(", ".join(map(str, r))) for r in rows]
print(f"\nCorrelation of overall score per story (1 = perfect agreement): {pearson(ho, ao):.2f}")
print("\nPer condition, SAME stories only:\ncondition, n, human_overall, ai_overall")
cond_rows = [["condition","n","human_overall","ai_overall"]]
for c in sorted({key[i] for i in ids}):
    s = [i for i in ids if key[i] == c]
    r = [c, len(s), round(statistics.mean(statistics.mean(hum[i]) for i in s),2), round(statistics.mean(statistics.mean(ai[i]) for i in s),2)]
    cond_rows.append(r); print(", ".join(map(str, r)))
print("\nBiggest disagreements (story id, condition, human overall, ai overall):")
for i in sorted(ids, key=lambda i: -abs(statistics.mean(hum[i])-statistics.mean(ai[i])))[:5]:
    print(i, key[i], round(statistics.mean(hum[i]),1), round(statistics.mean(ai[i]),1))
with open(os.path.join(rd, "agreement_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerows(rows); w.writerow([]); w.writerows(cond_rows)
print("\nSaved agreement_summary.csv")
