"""Build the human-written prompt set for the "replay" rows (base-model answers to plain chat prompts, no tools).

    python build_prompts.py [--out prompts.jsonl] [--report overlap_report.md] [--n 1200] [--seed 0]

Sources (human-written only; nothing produced by Claude or GPT may enter training rows):
  OpenAssistant/oasst2   Apache-2.0    first user turns (parent_id null), lang en or es, not deleted, review passed
  databricks/databricks-dolly-15k  CC-BY-SA-3.0   instruction without context, written by Databricks employees
Eval sets used only to DROP overlapping prompts, never as prompts: google/IFEval (541), TIGER-Lab/MMLU-Pro (test).

Pipeline: load -> length/shape filter -> drop tool-use asks -> drop near-duplicates (MinHash, 5-gram, Jaccard >= 0.8)
-> drop prompt-injection lines -> drop eval overlap (see overlap_control) -> categorise -> quota sample with a fixed seed.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from generate import INJECTION

HERE = Path(__file__).resolve().parent
MIN_CHARS, MAX_CHARS = 20, 1500
DEDUP_JACCARD = 0.8
SHINGLE = 8             # words per shingle for the eval-overlap control
OVERLAP_JACCARD = 0.5   # drop at 8-gram Jaccard >= this against any eval prompt ...
OVERLAP_CONTAIN = 0.5   # ... or when >= this share of the prompt's own 8-grams occur in one eval prompt
SOFT_SHINGLE, SOFT_CONTAIN = 4, 0.6  # second, looser layer on 4-grams (catches light paraphrase of short prompts)

# category -> target share of the final set (re-balanced to what is available)
QUOTA = {"format_constraint": 0.25, "qa_reasoning": 0.30, "math": 0.15, "writing": 0.25, "other": 0.05}
ES_TARGET = 0.25        # target share of Spanish prompts inside each category (oasst2 only; Dolly is English)

TOOL_RE = re.compile(
    r"(https?://|www\.|\bsearch (the )?(web|internet|online)|\bbrowse\b|\bgoogle (it|this|for)\b|\buse (a |the |your )?(tool|tools|api|plugin|browser|terminal|function)\b|"
    r"\bcall (a |the )?(api|function|tool)\b|\bmake (an? )?(api|http) (call|request)|\bexecute (this|the|my) (code|command|script)|\brun (this|the|my) (code|command|script)\b|"
    r"\b(latest|current|today'?s|real[- ]time|breaking) (news|weather|price|stock|score|exchange rate)|\bright now\b|\bopen (the )?(file|url|link|website|page)\b|"
    r"\bread (the |my )?(file|attachment|document|pdf)\b|\bbusca(r)? en (internet|la web|google)|\bnavega(r)?\b|\bejecuta (este|el) (c[oó]digo|comando|script)|"
    r"\b(noticias|clima|tiempo) (de )?(hoy|actual)|\bahora mismo\b|\babre (el|la|este) (archivo|enlace|p[aá]gina)|\bconsulta (la |el )?(api|web|internet))",
    re.I)

FORMAT_RE = re.compile(
    r"(\b(at least|at most|no more than|fewer than|less than|exactly|minimum of|maximum of|up to|under|in)\s+\d+\s*(words?|sentences?|paragraphs?|bullets?|bullet points?|items?|lines?|characters?|letters?)\b|"
    r"\b\d+\s*(words?|sentences?|paragraphs?|bullet points?|lines?)\b.*\b(only|exactly|max|maximum|limit)|"
    r"\b(bullet(ed)? (list|points?)|numbered list|json|yaml|markdown|csv|all (lower|upper)\s?case|in capital letters|without (using )?(the (word|letter)|any (commas?|punctuation))|"
    r"do not (use|include|mention)|don'?t (use|include|mention)|end (your (answer|response|reply)|with)|start (your (answer|response|reply)|with)|"
    r"one (word|sentence|paragraph) (only)?|in (a )?single (sentence|paragraph)|title in|wrap .* in|format (it|your|the)|"
    r"(en|con|de) (m[aá]ximo|como m[ií]nimo|al menos|exactamente|menos de|m[aá]s de)\s+\d+\s*(palabras?|frases?|oraciones?|p[aá]rrafos?|l[ií]neas?|vi[nñ]etas?)|"
    r"lista (con vi[nñ]etas|numerada)|sin (usar )?(la palabra|la letra|comas|puntuaci[oó]n)|en (una sola|una) (frase|oraci[oó]n|palabra)|en formato|en may[uú]sculas|en min[uú]sculas|"
    r"termina (tu|la) (respuesta|frase)|empieza (tu|la) (respuesta|frase)))",
    re.I)
# A table only as an asked-for output shape: a bare "table|tabla" also tagged tablets, Table Mountain, SQL tables,
# "tabla periódica" and tablature as format constraints
TABLE_RE = re.compile(
    r"\b((in|as|into|using) (a |an )?((markdown|html|ascii) )?table|table format|(markdown|html|ascii) table|tabular|"
    r"(a|the) table (of|with|showing|listing|comparing)|(create|make|generate|give me|provide|show me) (me )?(a|an) table|"
    r"en (una |forma de |formato de )?tabla|formato de tabla|"
    r"(haz|haga|hacer|crea|crear|genera|generar|dame|realiza|realizar|muestra|mostrar)(me)? una tabla (de|con|que|semanal|comparativa))\b",
    re.I)
MATH_RE = re.compile(
    r"(\d\s*[-+*/×÷^=]\s*\d|\b(calculate|compute|solve|equation|percent(age)?|fraction|ratio|average of|\d+\s*%|per hour|per day|remainder|prime (number|factor)|"
    r"derivative|integral|probability|calcula|resuelve|ecuaci[oó]n|porcentaje|fracci[oó]n|promedio|probabilidad)\b)", re.I)
COUNT_RE = re.compile(r"\b(how many|how much|how long|how far|in total|each costs?|cu[aá]ntos?|cu[aá]nto|en total)\b", re.I)


WRITING_RE = re.compile(
    r"\b(write|compose|draft|rewrite|rephrase|paraphrase|translate|summari[sz]e|poem|story|essay|email|e-mail|letter|speech|slogan|caption|tweet|blog|"
    r"article|lyrics|haiku|dialogue|script|outline|brainstorm|describe|continue|"
    r"escribe|redacta|reescribe|resume|traduce|poema|cuento|historia|ensayo|correo|carta|discurso|canci[oó]n|art[ií]culo|descri(be|ba)|inventa|ideas para)\b", re.I)
QA_RE = re.compile(
    r"(\?|^(what|who|why|when|where|which|how|is|are|can|does|do|explain|define|list|name|give|tell|qu[eé]|qui[eé]n|por qu[eé]|cu[aá]ndo|d[oó]nde|cu[aá]l|c[oó]mo|explica|define|dime|menciona)\b)", re.I)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def shingles(text: str, n: int) -> set[int]:
    w = words(text)
    if len(w) < n:
        return {hash(" ".join(w))} if w else set()
    return {int(hashlib.md5(" ".join(w[i:i + n]).encode()).hexdigest()[:12], 16) for i in range(len(w) - n + 1)}


def categorise(text: str) -> str:
    if (FORMAT_RE.search(text) or TABLE_RE.search(text)) and len(text) > 60:
        return "format_constraint"
    n_numbers = len(re.findall(r"\d+(?:[.,]\d+)?", text))
    if (MATH_RE.search(text) and n_numbers >= 1) or (COUNT_RE.search(text) and n_numbers >= 2):
        return "math"
    if WRITING_RE.search(text):
        return "writing"
    if QA_RE.search(text):
        return "qa_reasoning"
    return "other"


def hf_revision(repo: str) -> str:
    from huggingface_hub import HfApi
    return HfApi().dataset_info(repo).sha


def load_sources() -> tuple[list[dict], dict]:
    from datasets import load_dataset
    meta = {}
    rows = []
    rev = hf_revision("OpenAssistant/oasst2")
    meta["oasst2"] = {"repo": "OpenAssistant/oasst2", "licence": "Apache-2.0", "revision": rev}
    ds = load_dataset("OpenAssistant/oasst2", revision=rev)
    raw = 0
    for split in ds:
        for r in ds[split]:
            if r["parent_id"] is not None or r["role"] != "prompter" or r["lang"] not in ("en", "es") or r["deleted"]:
                continue
            if r.get("review_result") is False:
                continue
            raw += 1
            rows.append({"source": "oasst2", "id": r["message_id"], "lang": r["lang"], "text": r["text"], "src_cat": None})
    meta["oasst2"]["first_user_turns_en_es"] = raw
    rev = hf_revision("databricks/databricks-dolly-15k")
    meta["dolly"] = {"repo": "databricks/databricks-dolly-15k", "licence": "CC-BY-SA-3.0", "revision": rev}
    ds = load_dataset("databricks/databricks-dolly-15k", revision=rev)["train"]
    n = 0
    for i, r in enumerate(ds):
        if r["context"].strip():
            continue  # keep single, self-contained instructions (no Wikipedia passage to paste in)
        n += 1
        rows.append({"source": "dolly", "id": "dolly-%05d" % i, "lang": "en", "text": r["instruction"], "src_cat": r["category"]})
    meta["dolly"]["no_context_instructions"] = n
    return rows, meta


def load_eval_sets() -> tuple[dict[str, str], dict]:
    from datasets import load_dataset
    out, meta = {}, {}
    rev = hf_revision("google/IFEval")
    meta["IFEval"] = {"repo": "google/IFEval", "licence": "Apache-2.0", "revision": rev}
    for r in load_dataset("google/IFEval", revision=rev)["train"]:
        out["ifeval-%s" % r["key"]] = r["prompt"]
    rev = hf_revision("TIGER-Lab/MMLU-Pro")
    meta["MMLU-Pro"] = {"repo": "TIGER-Lab/MMLU-Pro", "licence": "MIT", "revision": rev}
    for r in load_dataset("TIGER-Lab/MMLU-Pro", revision=rev)["test"]:
        out["mmlupro-%s" % r["question_id"]] = r["question"] + " " + " ".join(r["options"])
    meta["IFEval"]["prompts"] = sum(1 for k in out if k.startswith("ifeval"))
    meta["MMLU-Pro"]["questions"] = sum(1 for k in out if k.startswith("mmlupro"))
    return out, meta


def near_dedup(rows: list[dict]) -> list[dict]:
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=DEDUP_JACCARD, num_perm=128)
    kept = []
    for r in rows:
        sh = shingles(r["text"], 5)
        m = MinHash(num_perm=128)
        for s in sh:
            m.update(str(s).encode())
        if lsh.query(m):
            continue
        lsh.insert(r["id"], m)
        kept.append(r)
    return kept


class EvalIndex:
    """Inverted index: n-gram hash -> eval ids, for exact Jaccard and containment of a prompt against every eval text."""

    def __init__(self, evals: dict[str, str], n: int):
        self.n = n
        self.sets = {k: shingles(v, n) for k, v in evals.items()}
        self.inv = defaultdict(list)
        for k, s in self.sets.items():
            for h in s:
                self.inv[h].append(k)

    def best(self, text: str) -> tuple[float, float, str | None]:
        """(max Jaccard, max containment of the prompt in one eval text, id of the Jaccard-closest eval text)."""
        s = shingles(text, self.n)
        if not s:
            return 0.0, 0.0, None
        hits = Counter()
        for h in s:
            for k in self.inv.get(h, ()):
                hits[k] += 1
        bj, bc, bk = 0.0, 0.0, None
        for k, c in hits.items():
            j = c / (len(s) + len(self.sets[k]) - c)
            if j > bj:
                bj, bk = j, k
            bc = max(bc, c / len(s))
        return bj, bc, bk


def overlap_control(rows, evals):
    hard, soft = EvalIndex(evals, SHINGLE), EvalIndex(evals, SOFT_SHINGLE)
    kept, dropped = [], []
    for r in rows:
        j, c, k = hard.best(r["text"])
        sj, sc, sk = soft.best(r["text"])
        r["_hard"], r["_soft"] = (j, c, k), (sj, sc, sk)
        if j >= OVERLAP_JACCARD or c >= OVERLAP_CONTAIN or sc >= SOFT_CONTAIN:
            dropped.append(r)
        else:
            kept.append(r)
    return kept, dropped


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pools = defaultdict(lambda: {"en": [], "es": []})
    for r in rows:
        pools[r["category"]][r["lang"]].append(r)
    for cat in pools:
        for lang in pools[cat]:
            pools[cat][lang].sort(key=lambda r: r["id"])
            rng.shuffle(pools[cat][lang])
    want = {c: int(round(n * q)) for c, q in QUOTA.items()}
    chosen = []
    taken = Counter()
    for cat, w in want.items():
        es_w = int(round(w * ES_TARGET))
        for lang, k in (("es", es_w), ("en", w - es_w)):
            got = pools[cat][lang][:k]
            chosen += got
            taken[cat] += len(got)
            del pools[cat][lang][:k]
    # fill any shortfall (a thin category or language) from the leftovers, biggest pools first, deterministic
    short = n - len(chosen)
    leftovers = [r for cat in pools for lang in pools[cat] for r in pools[cat][lang]]
    leftovers.sort(key=lambda r: r["id"])
    rng.shuffle(leftovers)
    chosen += leftovers[:max(short, 0)]
    chosen.sort(key=lambda r: (r["category"], r["id"]))
    rng.shuffle(chosen)  # generation runs in file order: a run cut short still keeps the category and language mix
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "prompts.jsonl")
    ap.add_argument("--report", type=Path, default=HERE / "overlap_report.md")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, meta = load_sources()
    counts = [("loaded (oasst2 en/es first user turns + dolly no-context)", len(rows))]
    for r in rows:
        r["text"] = norm(r["text"])
    rows = [r for r in rows if MIN_CHARS <= len(r["text"]) <= MAX_CHARS]
    counts.append(("length %d-%d chars" % (MIN_CHARS, MAX_CHARS), len(rows)))
    rows = [r for r in rows if "```" not in r["text"] and len(words(r["text"])) >= 4]
    counts.append(("no code fences, >= 4 words", len(rows)))
    rows = [r for r in rows if not TOOL_RE.search(r["text"])]
    counts.append(("no tool-use / browsing / live-data asks", len(rows)))
    rows = [r for r in rows if not INJECTION.search(r["text"])]
    counts.append(("no prompt-injection lines", len(rows)))
    rows.sort(key=lambda r: (r["source"], r["id"]))
    rows = near_dedup(rows)
    counts.append(("near-duplicate removal (5-gram MinHash >= %.1f)" % DEDUP_JACCARD, len(rows)))
    evals, emeta = load_eval_sets()
    meta.update(emeta)
    rows, dropped = overlap_control(rows, evals)
    counts.append(("eval overlap removed (IFEval + MMLU-Pro)", len(rows)))
    for r in rows:
        r["category"] = categorise(r["text"])
    avail = Counter(r["category"] for r in rows)
    final = sample(rows, args.n, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for i, r in enumerate(final):
            f.write(json.dumps({"id": "%s:%s" % (r["source"], r["id"]), "source": r["source"], "lang": r["lang"],
                                "category": r["category"], "prompt": r["text"]}, ensure_ascii=False) + "\n")

    # report
    closest = sorted((r for r in rows), key=lambda r: -r["_hard"][0])[:10]
    softest = sorted((r for r in rows), key=lambda r: -r["_soft"][1])[:10]
    by_src = Counter(r["source"] for r in final)
    by_cat = Counter(r["category"] for r in final)
    by_lang = Counter(r["lang"] for r in final)
    why = Counter("8-gram" if (r["_hard"][0] >= OVERLAP_JACCARD or r["_hard"][1] >= OVERLAP_CONTAIN) else "4-gram" for r in dropped)
    L = ["# Replay prompts: overlap control", "",
         "Generated by `build_prompts.py` (seed %d). Eval texts are used only to drop prompts, never as prompts." % args.seed, "",
         "## Sources", "", "| Source | Licence | HF revision | Use |", "|---|---|---|---|"]
    for k in ("oasst2", "dolly"):
        L.append("| %s | %s | `%s` | prompts |" % (meta[k]["repo"], meta[k]["licence"], meta[k]["revision"]))
    for k, use in (("IFEval", "overlap control only (%d prompts)" % meta["IFEval"]["prompts"]),
                   ("MMLU-Pro", "overlap control only (%d test questions, question + options)" % meta["MMLU-Pro"]["questions"])):
        L.append("| %s | %s | `%s` | %s |" % (meta[k]["repo"], meta[k]["licence"], meta[k]["revision"], use))
    L += ["", "## Counts at each filter", "", "| Step | Remaining |", "|---|---|"]
    L += ["| %s | %d |" % c for c in counts]
    L += ["| categories available | %s |" % ", ".join("%s %d" % kv for kv in sorted(avail.items())),
          "| sampled (fixed seed) | %d |" % len(final), "",
          "Final mix: source %s; category %s; language %s." % (dict(by_src), dict(by_cat), dict(by_lang)), "",
          "## Overlap rule", "",
          "A prompt is dropped when, against any single eval text: 8-gram word Jaccard >= %.2f, or >= %.0f%% of its own 8-grams occur in that text (containment, so a short prompt copied inside a long eval prompt is caught), "
          "or >= %.0f%% of its 4-grams occur (looser second layer for light paraphrase). Comparisons are exact (inverted index), not MinHash. Prompts under N words use the whole prompt as one shingle."
          % (OVERLAP_JACCARD, OVERLAP_CONTAIN * 100, SOFT_CONTAIN * 100), "",
          "Dropped by overlap: %d (%s)." % (len(dropped), dict(why)), "", "### Dropped prompts (closest eval text)", ""]
    for r in sorted(dropped, key=lambda r: -max(r["_hard"][0], r["_soft"][1]))[:25]:
        L.append("- J8=%.2f C8=%.2f C4=%.2f `%s` vs `%s`: %s" % (r["_hard"][0], r["_hard"][1], r["_soft"][1], r["id"], r["_hard"][2] or r["_soft"][2], r["text"][:110].replace("\n", " ")))
    L += ["", "### Closest remaining pairs by 8-gram Jaccard (kept)", ""]
    for r in closest:
        L.append("- J8=%.3f `%s%s` vs `%s`: %s" % (r["_hard"][0], r["source"] + ":", r["id"], r["_hard"][2], r["text"][:110].replace("\n", " ")))
    L += ["", "### Closest remaining pairs by 4-gram containment (kept)", ""]
    for r in softest:
        L.append("- C4=%.3f `%s:%s` vs `%s`: %s" % (r["_soft"][1], r["source"], r["id"], r["_soft"][2], r["text"][:110].replace("\n", " ")))
    L += ["", "## Caveats", "",
          "- N-gram control does not catch topical or stylistic similarity. The format-constraint category (human-written, e.g. 'in at most 50 words') is in the style of IFEval, never its text.",
          "- oasst2 is crowd-written by volunteers; some may have pasted LLM-written prompts, which cannot be detected from the data. Dolly was written by Databricks staff who were told not to use outside LLMs. "
          "Dolly rows keep CC-BY-SA-3.0 attribution (share-alike); oasst2 is Apache-2.0.",
          "- Replies are generated by the base Gemma model, not by Claude or GPT.", ""]
    args.report.write_text("\n".join(L))
    print(json.dumps({"counts": counts, "dropped_overlap": len(dropped), "final": len(final), "cat": by_cat, "lang": by_lang, "src": by_src}, ensure_ascii=False))
    (args.out.parent / "sources.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
