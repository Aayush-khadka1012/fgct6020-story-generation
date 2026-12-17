import argparse, csv, json, os, random, statistics, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from generators import *
from metrics import all_metrics, auto_score, story_violations

PREMISES = [
 {"title":"The Potter of Multan","premise":"A potter in Multan makes a blue tile that remembers the voices of everyone who touches it.",
  "setting":"Multan, Punjab, Pakistan; use ordinary local personal names. Kashi kari (blue-glazed tilework) is a craft tradition, not a person or a place.",
  "interpretation":"The tile literally records and replays the voices of everyone who touches it.",
  "kw":["potter","tile","blue","voices","multan"], "forbidden":[]},
 {"title":"The Lantern Boy","premise":"A boy carries a lantern through a mountain village that has never seen sunlight.",
  "setting":"a remote mountain village in northern Pakistan; use ordinary local personal names.",
  "interpretation":"The village lies in permanent darkness (for example a deep gorge under endless cloud) and has never had sunlight. Never mention the sun, sunrise or sunset anywhere in the story.",
  "kw":["boy","lantern","mountain","village","sunlight"], "forbidden":["sun","sunrise","sunset","sunny","sunshine","sunbeam","sunbeams"]},
 {"title":"The Honest Weaver","premise":"A weaver is asked to stitch a banner for a king who cannot hear criticism.",
  "setting":"a fictional South Asian kingdom; invent the names.",
  "interpretation":"The king is not deaf; he is proud and punishes anyone who criticises him. The weaver must decide whether to be honest in the banner.",
  "kw":["weaver","banner","king","criticism"], "forbidden":["deaf","blind"]},
 {"title":"The Last Bus","premise":"A girl misses the last bus home and meets a driver who knows every village by its song.",
  "setting":"a rural area of Punjab, Pakistan; use ordinary local personal names.",
  "interpretation":"The girl is a child or teenager travelling alone. The driver knows each village by its own song.",
  "kw":["girl","bus","driver","village","song"], "forbidden":[]},
 {"title":"The River Doctor","premise":"A doctor travels by boat to treat villages along a flooding river.",
  "setting":"villages along the Indus river during monsoon floods in Pakistan; use ordinary local personal names.",
  "interpretation":"The doctor moves by boat from village to village and the story shows at least one patient being treated.",
  "kw":["doctor","boat","villages","river","flooding"], "forbidden":[]},
]
CONDS = ["A_markov","B_llm_plain","C_llm_structured","D_plan_and_check","E_checked_no_plan"]

def make_row(o, p):
    m = all_metrics(o["text"], p["kw"], p["forbidden"], o.get("truncated", 0))
    viol = story_violations(o["text"], m); m["n_violations"] = len(viol); m["violations"] = ";".join(viol)
    return {"title":o["title"],"condition":o["condition"],"seed":o["seed"],**m}

def generate_checked(llm, p, user, seed, attempts):
    """Constrained decoding (premise-contradicting words + name blocklist banned) + best-of-N by checks."""
    ban = list(dict.fromkeys(p["forbidden"] + BLOCKED_TOKENS))
    best, best_s, best_tr, log = None, -99, 0, []
    for k in range(attempts):
        t = llm.chat(SYS_C, user, seed + 1000*(k+1), forbidden=ban); tr = llm.last_truncated
        m = all_metrics(t, p["kw"], p["forbidden"], tr); viol = story_violations(t, m)
        s = auto_score(m) - 0.7*len(viol); log.append({"score":round(s,2),"violations":viol})
        if s > best_s: best, best_s, best_tr = t, s, tr
    return best, best_tr, log, ban

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=2, help="stories per premise per condition")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attempts", type=int, default=3, help="attempts for the self-check in D and E")
    ap.add_argument("--conditions", default="A,B,C,D,E")
    ap.add_argument("--limit-premises", type=int, default=5)
    ap.add_argument("--tag", default="v2_3", help="results go to results_<tag>")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run with the same --tag")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--mock-llm", action="store_true", help="pipeline test only")
    a = ap.parse_args()
    on = set(a.conditions.split(","))
    if a.skip_llm: on &= {"A"}
    root = os.path.join(os.path.dirname(__file__), "..")
    rd = os.path.join(root, f"results_{a.tag}"); os.makedirs(rd, exist_ok=True)
    corpus = open(os.path.join(root,"data","corpus.txt"), encoding="utf-8").read()
    mk = Markov(corpus)
    llm = None
    if on - {"A"}: llm = FakeLLM() if a.mock_llm else LLM(a.model)
    path = os.path.join(rd, "outputs.jsonl"); done = {}
    if a.resume and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                o = json.loads(line); done[(o["title"], o["condition"], o["seed"])] = o
        print(f"Resuming: {len(done)} stories already done")
    json.dump(vars(a), open(os.path.join(rd,"run_config.json"),"w"), indent=2)
    fout = open(path, "a" if a.resume else "w", encoding="utf-8")
    rows, outs = [], []
    for pi, p in enumerate(PREMISES[:a.limit_premises]):
        for i in range(a.n):
            seed = a.seed + 100*pi + i
            def run_A(): return mk.generate(150, seed, p["kw"]), {"prompt":"markov"}, 0
            def run_B():
                t = llm.chat(SYS_B, prompt_B(p), seed); return t, {"prompt":prompt_B(p)}, llm.last_truncated
            def run_C():
                t = llm.chat(SYS_C, prompt_C(p), seed); return t, {"system":SYS_C,"prompt":prompt_C(p)}, llm.last_truncated
            def run_E():
                user = prompt_C(p)
                t, tr, log, ban = generate_checked(llm, p, user, seed, a.attempts)
                return t, {"prompt":user,"attempts":log,"constrained_words":ban}, tr
            def run_D():
                plan, tries = None, []
                for k in range(4):
                    raw = llm.chat(SYS_PLAN, PLAN_EXAMPLE + prompt_C(p), seed + 500*k, max_new=220, temperature=0.6)
                    cand, why = parse_plan(raw, p["kw"]); tries.append({"raw":raw,"result":why})
                    if cand: plan = cand; break
                user = prompt_D_write(p, plan) if plan else prompt_C(p)
                t, tr, log, ban = generate_checked(llm, p, user, seed, a.attempts)
                return t, {"plan":plan,"plan_valid":plan is not None,"plan_tries":tries,"prompt":user,
                           "attempts":log,"constrained_words":ban}, tr
            for c, fn in zip(CONDS, [run_A, run_B, run_C, run_D, run_E]):
                if c[0] not in on: continue
                key = (p["title"], c, seed)
                if key in done:
                    o = done[key]; print(f"skip (already done) {p['title']} | {c} | seed {seed}", flush=True)
                else:
                    t0 = time.time(); text, meta, tr = fn()
                    o = {"title":p["title"],"condition":c,"seed":seed,"model":a.model,"text":text,"truncated":tr,**meta}
                    fout.write(json.dumps(o, ensure_ascii=False)+"\n"); fout.flush()
                    print(f"done {p['title']} | {c} | seed {seed} | {time.time()-t0:.0f}s", flush=True)
                outs.append(o); rows.append(make_row(o, p))
    fout.close()
    with open(os.path.join(rd,"metrics.csv"),"w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keys = [k for k,v in rows[0].items() if isinstance(v,(int,float)) and k!="seed"]
    with open(os.path.join(rd,"summary.csv"),"w",newline="",encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["condition","n_stories"]+keys)
        for c in CONDS:
            sub = [r for r in rows if r["condition"]==c]
            if sub: w.writerow([c,len(sub)]+[round(statistics.mean(r[k] for r in sub),3) for k in keys])
    order = list(range(len(outs))); random.Random(a.seed).shuffle(order)
    with open(os.path.join(rd,"human_rating_sheet.csv"),"w",newline="",encoding="utf-8-sig") as f, \
         open(os.path.join(rd,"ratings_key.csv"),"w",newline="",encoding="utf-8-sig") as g:
        w = csv.writer(f); k = csv.writer(g)
        w.writerow(["id","premise","text","coherence_1to5","premise_fidelity_1to5","originality_1to5","narrative_structure_1to5","cultural_fit_1to5","notes"])
        k.writerow(["id","title","condition","seed"])
        for rid, idx in enumerate(order, 1):
            o = outs[idx]; prem = next(p["premise"] for p in PREMISES if p["title"]==o["title"])
            w.writerow([rid, prem, o["text"], "", "", "", "", "", ""]); k.writerow([rid,o["title"],o["condition"],o["seed"]])
    print("Saved results to", os.path.abspath(rd))
if __name__ == "__main__": main()
