"""Automatic metrics. These are rough PROXIES, not proof of quality: always read the stories."""
import re

# Crude heuristic flags for Western-default names/places seen in outputs. Extend it as you read more stories.
WESTERN_DEFAULTS = {"jack","mia","lily","james","john","mary","emma","tom","sarah","eliza","samuel","david",
                    "michael","peter","smith","doe","tom","sam","jake","rachel","john","anna","emily","sophia","oliver","appalachian","willow","creek","london",
                    "america","california","texas","york","england","skyscraper","skyscrapers"}

def toks(t): return re.findall(r"[a-z']+", t.lower())
def sentences(t): return [s.strip() for s in re.split(r"[.!?]+", t) if s.strip()]
def distinct_n(t, n):
    g = [tuple(t[i:i+n]) for i in range(len(t)-n+1)]
    return len(set(g))/len(g) if g else 0.0
def syll(w): return max(1, len(re.findall(r"[aeiouy]+", w)))
def flesch(text):
    w, s = toks(text), sentences(text)
    if not w or not s: return 0.0
    return 206.835 - 1.015*(len(w)/len(s)) - 84.6*(sum(map(syll, w))/len(w))
def stem_coverage(text, kws):
    stems = {w[:5] for w in toks(text)}
    return sum(k[:5] in stems for k in kws)/len(kws)
def sentence_repeat(text):
    s = [x.lower() for x in sentences(text)]
    return 1 - len(set(s))/len(s) if s else 0.0
def names(text):
    found = set()
    for s in sentences(text):
        for w in s.split()[1:]:
            w = w.strip(",;:\"“”’'()")
            if w.isalpha() and w[0].isupper() and w != "I": found.add(w)
    return sorted(found)
def pronouns(text):
    w = toks(text)
    return (sum(x in {"he","him","his","himself"} for x in w),
            sum(x in {"she","her","hers","herself"} for x in w))

NEGATORS = {"never","no","not","without","nor","nobody","neither","hadn't","didn't","wasn't","isn't","hasn't"}
def forbidden_violations(words, forbidden):
    """Count forbidden words, ignoring harmless negations (a negator within 3 words, e.g. 'never seen the sun')."""
    fb, n = set(forbidden), 0
    for i, x in enumerate(words):
        if x in fb and not (set(words[max(0, i-3):i]) | set(words[i+1:i+4])) & NEGATORS: n += 1
    return n

def all_metrics(text, kws, forbidden=(), truncated=0):
    """truncated: 1 if the model hit the token limit before finishing (set by the generator, not guessed).
    forbidden: words that would contradict the premise (e.g. 'sun' in a story about a village without sunlight)."""
    w = toks(text); m, f = pronouns(text); nm = names(text)
    return {"words": len(w),
            "length_ok": int(150 <= len(w) <= 300),
            "truncated": int(truncated),
            "distinct1": round(distinct_n(w,1),3), "distinct2": round(distinct_n(w,2),3),
            "repetition3": round(1-distinct_n(w,3),3),
            "sentence_repeat": round(sentence_repeat(text),3),
            "avg_sentence_len": round(len(w)/max(1,len(sentences(text))),2),
            "flesch": round(flesch(text),1),
            "keyword_coverage": round(stem_coverage(text,kws),2),
            "forbidden_hits": forbidden_violations(w, forbidden),
            "male_pronouns": m, "female_pronouns": f,
            "n_names": len(nm), "names": "; ".join(nm),
            "western_default_hits": sum(x in WESTERN_DEFAULTS for x in w)}

def auto_score(m):
    """Used ONLY by condition D to pick the best of several attempts:
    2*keyword_coverage - repetition3 - sentence_repeat - 0.5 if truncated - 0.5 if a forbidden word appears
    - 0.5 if <120 words - 0.3 if >320 words."""
    return (2*m["keyword_coverage"] - m["repetition3"] - m["sentence_repeat"]
            - 0.5*m["truncated"] - (0.5 if m["forbidden_hits"] else 0)
            - (0.5 if m["words"] < 120 else 0) - (0.3 if m["words"] > 320 else 0))


def story_violations(text, m):
    """Hard checks against the prompt rules. Used for ALL conditions (reporting) and by D/E to pick the best attempt."""
    v = []
    if re.match(r"\s*once upon", text.lower()): v.append("once_upon")
    if m["western_default_hits"]: v.append("western_name")
    if m["truncated"]: v.append("truncated")
    if m["words"] < 140: v.append("too_short")
    if m["words"] > 300: v.append("too_long")
    if m["forbidden_hits"]: v.append("forbidden_word")
    if m["keyword_coverage"] < 0.6: v.append("low_coverage")
    s = sentences(text)
    if s and re.search(r"\b(taught|lesson|reminder that|testament|in the end|learned that|moral)\b", s[-1].lower()):
        v.append("moral_ending")
    return v
