"""Average ratings per condition.
  python src/analyze_ratings.py results_v2_3                      (your own sheet: human_rating_sheet.csv)
  python src/analyze_ratings.py results_v2_3 ai_ratings.csv       (another rater's sheet with the same ids)"""
import csv, os, statistics, sys
rd = os.path.join(os.path.dirname(__file__), "..", sys.argv[1] if len(sys.argv) > 1 else "results_v2_3")
name = sys.argv[2] if len(sys.argv) > 2 else "human_rating_sheet.csv"
sheet_path = name if os.path.exists(name) else os.path.join(rd, name)
key = {r["id"]: r["condition"] for r in csv.DictReader(open(os.path.join(rd,"ratings_key.csv"),encoding="utf-8-sig"))}
sheet = list(csv.DictReader(open(sheet_path,encoding="utf-8-sig")))
cols = ["coherence_1to5","premise_fidelity_1to5","originality_1to5","narrative_structure_1to5","cultural_fit_1to5"]
by = {}
for r in sheet:
    for c in cols:
        try: by.setdefault((key[r["id"]], c), []).append(float(r[c]))
        except (ValueError, KeyError): pass
conds = sorted({c for c,_ in by})
if not conds: print("No ratings found."); raise SystemExit
out = "ratings_summary.csv" if name == "human_rating_sheet.csv" else f"ratings_summary_{os.path.splitext(os.path.basename(name))[0]}.csv"
with open(os.path.join(rd,out),"w",newline="",encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["condition"]+cols+["overall"])
    for c in conds:
        vals = [statistics.mean(by[(c,k)]) if by.get((c,k)) else None for k in cols]
        w.writerow([c]+[round(v,2) if v is not None else "" for v in vals]+[round(statistics.mean(v for v in vals if v is not None),2)])
print(open(os.path.join(rd,out),encoding="utf-8").read())
