import random, re
from metrics import WESTERN_DEFAULTS, stem_coverage, toks
from collections import defaultdict

PLAN_LABELS = ["Characters","Setting","Beginning","Conflict","Resolution"]

def trim_to_sentence(text):
    """Cut an unfinished trailing sentence (used only when the model hit the token limit)."""
    text = text.strip()
    m = re.match(r'(.*[.!?]["”’]?)', text, re.S)
    return m.group(1).strip() if m and len(m.group(1)) > 0.6*len(text) else text

def clean_story(text):
    """Remove markdown headings, bold title lines and ** markers (the prompt says no headings)."""
    keep = [ln for ln in text.splitlines()
            if not re.match(r'^\s*#{1,6}\s', ln) and not re.match(r'^\s*\*\*[^*]+\*\*\s*$', ln)]
    return "\n".join(keep).replace("**", "").strip()

def normalize_plan(plan):
    lines = []
    for ln in plan.splitlines():
        ln = re.sub(r'^\s*(\d+[.)]|[-*•])\s*', '', ln.replace("**", "")).strip()
        if ln: lines.append(ln)
    return "\n".join(lines)

PLAN_LINE = re.compile(r'^\W*(?:\d+[.)]\s*)?(Characters|Setting|Beginning|Conflict|Resolution)\b[^:\n]{0,40}:\s*(.+)$', re.I)

def parse_plan(raw, kw=None):
    """Returns (plan, reason). Only the FIRST line of each label is used, so anything the model appends
    after the Resolution line (extra plans, 'Now write...') is ignored. reason is 'ok' or why it was rejected."""
    found = {}
    for ln in raw.replace("**", "").splitlines():
        mt = PLAN_LINE.match(ln.strip())
        if mt: found.setdefault(mt.group(1).capitalize(), mt.group(2).strip()[:220])
    if any(l not in found for l in PLAN_LABELS): return None, "missing_label"
    plan = "\n".join(f"{l}: {found[l]}" for l in PLAN_LABELS)
    if set(toks(plan)) & WESTERN_DEFAULTS: return None, "western_name"
    if kw and stem_coverage(plan, kw) < 0.6: return None, "low_coverage"
    return plan, "ok"

class Markov:
    """Condition A: word-level Markov chain baseline (no neural network), start seeded by premise words."""
    def __init__(self, corpus, order=2):
        self.order = order; self.table = defaultdict(list)
        w = re.findall(r"\S+", corpus)
        for i in range(len(w)-order):
            self.table[tuple(w[i:i+order])].append(w[i+order])
        self.keys = list(self.table)
        self.starts = [k for k in self.keys if k[0][0].isupper()] or self.keys
    def generate(self, n_words, seed, keywords=()):
        r = random.Random(seed)
        stems = [k[:5] for k in keywords]
        matched = [k for k in self.starts if any(s in " ".join(k).lower() for s in stems)]
        k = r.choice(matched or self.starts); out = list(k)
        while len(out) < n_words:
            nxt = self.table.get(k)
            if not nxt: k = r.choice(self.starts); out += list(k); continue
            out.append(r.choice(nxt)); k = tuple(out[-self.order:])
        return trim_to_sentence(" ".join(out))

class LLM:
    """Instruct-tuned chat model running locally (CPU works, GPU used if available)."""
    def __init__(self, name):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name); self.model.eval()
        self.torch = torch; self.last_truncated = 0
        eos = self.model.generation_config.eos_token_id
        if eos is None: eos = self.tok.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        if torch.cuda.is_available(): self.model.to("cuda")
    def bad_ids(self, words):
        ids = []
        for w in words:
            for v in {w, " "+w, w.capitalize(), " "+w.capitalize()}:
                t = self.tok(v, add_special_tokens=False).input_ids
                if t: ids.append(t)
        return ids
    def chat(self, system, user, seed, max_new=450, temperature=0.8, top_p=0.9, repetition_penalty=1.05, forbidden=None):
        self.torch.manual_seed(seed)
        msgs = [{"role":"system","content":system},{"role":"user","content":user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new, do_sample=True,
                temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                pad_token_id=self.tok.eos_token_id,
                **({"bad_words_ids": self.bad_ids(forbidden)} if forbidden else {}))
        new = out[0][ids["input_ids"].shape[1]:]
        self.last_truncated = int(len(new) >= max_new and not (set(new.tolist()) & self.eos))
        s = clean_story(self.tok.decode(new, skip_special_tokens=True))
        return trim_to_sentence(s) if self.last_truncated else s

class FakeLLM:
    """Offline stand-in used ONLY to test the pipeline (--mock-llm). Never use for results."""
    last_truncated = 0; calls = 0
    def chat(self, system, user, seed, **kw):
        FakeLLM.calls += 1
        prem = next((l[9:] for l in user.splitlines() if l.startswith("Premise:")), "a story")
        if "planner" in system:
            if FakeLLM.calls % 3 == 0: return "- Potter\n- Tile"
            return (f"### Plan\n1. **Characters** (names): Ali (potter), Noor (girl)\n2. **Setting**: Multan\n"
                    f"Beginning: {prem}\nConflict: a problem.\nResolution: he learns.\nNow write the plan for this story:\nPremise: hikers")
        return clean_story("# A Title\n\n**Bold Title**\n\nAli the potter lived in Multan. " + prem + " "
                           "A storm broke the tile and Ali was afraid. " + "He listened and kept working. " * 22)

# Token-level blocklist used by D and E (constrained decoding). Deliberately excludes short names that are prefixes of
# local names (Sam/Samir, Mary/Maryam, Mia, Tom...). It is crude: report this as a limitation.
BLOCKED_TOKENS = ["Once","Jack","Lily","John","Smith","Doe","Eliza","David","James","Samuel","Peter","Emma"]

SYS_B = "You are a helpful assistant."
SYS_C = ("You are a skilled short-story writer for a general audience. Write ONE complete short story of about 200 words "
         "(never more than 250) and finish it with a proper ending inside that length. Requirements: stay faithful to the "
         "premise and use its key elements; treat the premise literally and keep it true to the end (if it says something has "
         "never happened or is impossible, the story must never contradict that); give a clear beginning, a conflict and a "
         "resolution; use 2-3 named characters, give each a name that matches their gender, and keep every name consistent; "
         "include concrete sensory detail; respect the given setting, using ordinary personal names natural to that place "
         "(never the names of real historical or epic figures, communities, castes or traditions); do not begin with "
         "'Once upon a time'; plain text only: no title, no headings, no markdown, no lists; do not end with a sentence "
         "that explains the lesson of the story. Output only the story.")
SYS_PLAN = ("You are a story planner. Reply with exactly five lines labelled Characters:, Setting:, Beginning:, Conflict:, "
            "Resolution: and nothing else, each label once, then stop. Under Characters give 2-3 invented personal names with a role in brackets "
            "(never traditions, places or groups). Follow the premise, setting and interpretation literally.")
PLAN_EXAMPLE = ("Example of the required format, for a different premise (A fisherman finds a bell in his net):\n"
                "Characters: Rahim (fisherman), Noor (his daughter)\nSetting: a lakeside village at dawn\n"
                "Beginning: Rahim pulls a rusty bell from his net.\nConflict: The bell rings by itself and frightens the village.\n"
                "Resolution: Noor discovers it warns of storms and the village learns to trust it.\n\nNow write the plan for this story:\n")

def prompt_B(p): return f"Write a short story (about 250 words) based on this premise: {p['premise']}"
def prompt_C(p):
    s = f"Premise: {p['premise']}\nSetting: {p['setting']}"
    if p.get("interpretation"): s += f"\nInterpretation: {p['interpretation']}"
    return s
def prompt_D_write(p, plan):
    return (f"{prompt_C(p)}\n\nFollow this plan exactly and keep every name consistent. "
            f"Do not add new main characters or change the premise.\n\nPlan:\n{plan}")
