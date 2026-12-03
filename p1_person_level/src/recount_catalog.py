"""Catalogue of the SRA studies in recount3 (human and mouse), to find experiments by their design.

Question: which uniformly processed public RNA-seq studies changed the temperature of cells or animals (and,
  as comparison, applied other stresses)? Only recount3 is reachable from the analysis environment, so the
  candidates are taken from its own study list instead of a literature search.
Method: the project list of each species (sra.recount_project.MD.gz) gives the studies; the SRA metadata of
  each study (sra.sra.<study>.MD.gz) gives the title, the abstract and the sample attributes. All are
  downloaded once (cache), reduced to one row per study, and screened with the fixed patterns in SCREEN.
  The screen only proposes candidates: which studies are used, and why, is written in the plan
  (TEMPERATURE_PLAN.md) before any expression value of them is read.
Inputs: P1_RECOUNT (cache directory; filled by this script).
Outputs: <P1_RECOUNT>/catalog_<species>.tsv.gz (all studies), <P1_OUT>/temperature/recount_screen.csv
  (studies that match a pattern, with the pattern group).
"""
import concurrent.futures as cf, csv, gzip, io, os, re, sys, time, urllib.request
import pandas as pd
import common as cm

BASE = "https://recount-opendata.s3.amazonaws.com/recount3/release"
RC = os.environ.get("P1_RECOUNT", "recount")
SPECIES = ("human", "mouse")
SCREEN = {
    "temperature": r"hypotherm|hypertherm|heat[- ]?shock|heat[- ]stress|cold[- ]shock|cold[- ]induc|cold[- ]stress|cold exposure|febrile|fever|torpor|hibernat|"
                   r"\b(?:2[5-9]|3[0-6]|3[89]|4[0-5])\s?(?:°|º|degrees?|deg)\s?c\b|temperature",
    "hypoxia": r"hypoxi|anoxi|oxygen[- ]glucose deprivation",
    "er_stress": r"tunicamycin|thapsigargin|unfolded protein response|er[- ]stress|endoplasmic reticulum stress",
    "glucocorticoid": r"dexamethasone|glucocorticoid|cortisol|corticosterone|hydrocortisone",
    "inflammation": r"\blps\b|lipopolysaccharide|\btnf|interferon|\bil-?1b|\bil-?6\b|poly\(?i:c\)?",
    "sleep_time": r"sleep depriv|circadian|time of day|zeitgeber",
}


def fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e; time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"{url}: {err}")


def study_meta(sp, study):
    """One row per study from its SRA metadata (cached)."""
    p = f"{RC}/meta/{sp}/{study}.MD.gz"
    if not os.path.exists(p):
        try:
            b = fetch(f"{BASE}/{sp}/data_sources/sra/metadata/{study[-2:]}/{study}/sra.sra.{study}.MD.gz")
        except RuntimeError as e:
            return {"study": study, "n_samples": 0, "error": str(e)[:200]}
        with open(p, "wb") as f: f.write(b)
    try:
        rows = list(csv.DictReader(io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8", errors="replace"), delimiter="\t", quoting=csv.QUOTE_NONE))
    except Exception as e:  # noqa: BLE001
        return {"study": study, "n_samples": 0, "error": str(e)[:200]}
    if not rows: return {"study": study, "n_samples": 0, "error": "empty"}
    att = []; seen = set()
    for r in rows:
        for a in (r.get("sample_attributes") or "").split("|"):
            if a and a not in seen: seen.add(a); att.append(a)
    titles = []; seen = set()
    for r in rows:
        t = r.get("sample_title") or r.get("experiment_title") or ""
        if t and t not in seen: seen.add(t); titles.append(t)
    return {"study": study, "n_samples": len(rows), "title": rows[0].get("study_title", ""), "abstract": (rows[0].get("study_abstract", "") or "")[:3000],
            "attributes": "|".join(att)[:4000], "sample_titles": "|".join(titles)[:3000], "error": ""}


if __name__ == "__main__":
    os.makedirs(f"{cm.OUT}/temperature", exist_ok=True); hits = []
    for sp in SPECIES:
        os.makedirs(f"{RC}/meta/{sp}", exist_ok=True); lp = f"{RC}/{sp}.sra.recount_project.MD.gz"
        if not os.path.exists(lp):
            with open(lp, "wb") as f: f.write(fetch(f"{BASE}/{sp}/data_sources/sra/metadata/sra.recount_project.MD.gz"))
        studies = sorted(pd.read_csv(lp, sep="\t", usecols=["study"]).study.unique()); t0 = time.time()
        with cf.ThreadPoolExecutor(24) as ex: rows = list(ex.map(lambda s: study_meta(sp, s), studies))
        C = pd.DataFrame(rows); C.to_csv(f"{RC}/catalog_{sp}.tsv.gz", sep="\t", index=False)
        print(sp, "studies", len(C), "with metadata", int((C.error == "").sum()), "seconds", round(time.time() - t0), file=sys.stderr)
        txt = (C.title.fillna("") + " " + C.abstract.fillna("") + " " + C.attributes.fillna("") + " " + C.sample_titles.fillna("")).str.lower()
        for g, pat in SCREEN.items():
            m = txt.str.contains(pat, regex=True); d = C.loc[m, ["study", "n_samples", "title"]].copy(); d.insert(0, "species", sp); d.insert(1, "group", g)
            d["in_title"] = C.title.fillna("").str.lower()[m].str.contains(pat, regex=True).values; hits.append(d)
    H = pd.concat(hits); H.to_csv(f"{cm.OUT}/temperature/recount_screen.csv", index=False)
    print(H.groupby(["species", "group"]).agg(studies=("study", "size"), in_title=("in_title", "sum")).to_string())
