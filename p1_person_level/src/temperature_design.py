"""Contrasts for the temperature comparison, read from the SRA metadata only (TEMPERATURE_PLAN.md).

Question: which runs of which recount3 studies form each contrast (warmer against cooler for the temperature
  experiments, treated against control for the comparison stresses)?
Method: one fixed rule per contrast on the sample title and the sample attributes of the study (metadata
  cached by recount_catalog.py). A rule returns the group of a run ('high' = warmer or treated, 'low' =
  cooler or control), a block (paired design; removed before the test statistic) and a unit (runs of one
  unit are technical replicates and are summed). No expression value is read here: the table written by
  this script is committed together with the plan, before any expression value of these studies is read.
Inputs: <P1_RECOUNT>/meta/<species>/<study>.MD.gz.
Outputs: <P1_OUT>/temperature/temperature_contrasts.csv (one row per run).
"""
import csv, gzip, io, os, re
import pandas as pd
import common as cm

RC = os.environ.get("P1_RECOUNT", "recount")


def attr(a, *keys):
    for k in keys:
        if a.get(k): return a[k]
    return ""


def by(title_high, title_low, block=None):
    """Rule from two regular expressions on the sample title; block = regular expression with one group."""
    def rule(t, a):
        g = "high" if re.search(title_high, t) else "low" if re.search(title_low, t) else None
        return (g, re.search(block, t).group(1) if g and block else "", "") if g else None
    return rule


def treg(t, a):   # ERP020468: regulatory T cells of three donors, each cultured at 37 and at 33 degrees
    if "regulatory" not in attr(a, "cell type", "cell_type"): return None
    gc = a.get("growth condition", ""); g = "high" if "37C" in gc else "low" if "33C" in gc else None
    return (g, a.get("individual", ""), "") if g else None


def nih3t3_shift(t, a):   # SRP081516: 16 h at the first temperature, then shifted; '33-88' is a typing error of the submitter for '33-38'
    m = re.match(r"(38-33|33-38|33-88)_T(\d)_RNAseq", t)
    if not m: return None
    first_warm = m.group(1) == "38-33"; h = int(m.group(2))
    if h == 0: return ("high" if first_warm else "low", "", "")            # still at the first temperature (16 h)
    if h in (6, 9): return ("low" if first_warm else "high", "", "")       # 6 or 9 h at the second temperature
    return None                                                            # 1 and 3 h after the shift: in transition, not used


def tissue_heat(tissue):   # SRP189061: lactating mice kept at 36 (heat stress) or 25 degrees ambient temperature
    def rule(t, a):
        if a.get("tissue", "").lower() != tissue: return None
        return ("high" if a.get("stress") == "heat stress" else "low", "", "")
    return rule


def attr_rule(key, high, low, block=None, where=None):
    def rule(t, a):
        if where and not where(t, a): return None
        v = a.get(key, ""); g = "high" if re.fullmatch(high, v) else "low" if re.fullmatch(low, v) else None
        return (g, a.get(block, "") if block else "", "") if g else None
    return rule


def spheroid_hypoxia(t, a):   # SRP136263: every sample was sequenced on two lanes; pairs share the cell line and the induction
    m = re.match(r"(Control|Hypoxia)_48hour_lane\d_(\d+)$", t)
    if not m: return None
    return ("high" if m.group(1) == "Hypoxia" else "low", a.get("iPSc_cell_line", "") + "/" + a.get("induction_experiment", ""), m.group(2))


# id, class, species, study, description, rule.   class: mild = within 32 to 39 degrees; heat_shock = 42 degrees and above or
# labelled heat shock; other classes are the comparison stresses. Ids with a letter suffix are variants (not counted in the rules).
CONTRASTS = [
    ("T1", "mild", "human", "ERP020468", "regulatory T cells, 37 against 33 degrees, paired by donor", treg),
    ("T2", "mild", "mouse", "SRP081516", "NIH3T3 fibroblasts, 38 against 33 degrees (6 h or longer at the temperature)", nih3t3_shift),
    ("T3", "mild", "mouse", "SRP015331", "embryonic fibroblasts, 37 against 32 degrees", by(r"^Mock_37-", r"^Mock_32-")),
    ("T4", "mild", "human", "SRP034737", "neural aggregates from stem cells, 39 (24 h) against 37 degrees", attr_rule("sample group", r"39C for 24 hrs", r"37C control")),
    ("T5", "mild_in_vivo", "mouse", "SRP189061", "hypothalamus of mice at 36 against 25 degrees ambient temperature", tissue_heat("hypothalamus")),
    ("T5b", "mild_in_vivo", "mouse", "SRP189061", "pituitary of the same mice", tissue_heat("pituitary")),
    ("T5c", "mild_in_vivo", "mouse", "SRP189061", "mammary gland of the same mice", tissue_heat("mammary gland")),
    ("H1", "heat_shock", "human", "SRP072687", "HEK293, heat shock against control (temperature not given in the metadata)", attr_rule("stress", r"heat shock", r"control")),
    ("H2", "heat_shock", "human", "ERP005426", "U2OS, 43 degrees for 4 h against untreated", attr_rule("individual", r"43-\d", r"37-\d")),
    ("H3", "heat_shock", "mouse", "SRP053191", "NIH3T3, heat stress 135 min against control", by(r"^HS 135min", r"^control 0min")),
    ("H3b", "heat_shock", "mouse", "SRP053191", "NIH3T3, heat stress 45 min against control", by(r"^HS 45min", r"^control 0min")),
    ("H4", "heat_shock", "mouse", "SRP100979", "quadriceps of wild-type mice after whole-body heat shock against sham", attr_rule("treatment group", r"Heat shock", r"Control heat shock", where=lambda t, a: a.get("genotype/variation") == "wild type")),
    ("X1", "deep_cold", "human", "SRP097613", "neurons from stem cells, 37 against 4 degrees (1 h and 4 h; block = duration)", by(r"^human 37c \dh", r"^human 4c \dh", block=r"^human \d+c (\dh)")),
    ("X2", "sleep_deprivation", "mouse", "SRP143453", "wild-type mice, 5 h sleep deprivation against home cage at the same time of day", by(r"^Wildtype harvested following 5 hours of sleep deprivation", r"^Wildtype homecage control")),
    ("C1", "hypoxia", "human", "SRP136263", "cortical spheroids, 48 h hypoxia against control (lanes summed, paired)", spheroid_hypoxia),
    ("C2", "hypoxia", "human", "SRP068971", "HEB astroglial cells, hypoxia against normoxia", by(r"^HEB\.hypoxia rep", r"^HEB rep")),
    ("C3", "er_stress", "mouse", "SRP053191", "NIH3T3, tunicamycin 405 min against control (same study and controls as H3)", by(r"^Tun 405min", r"^control 0min")),
    ("C3b", "er_stress", "mouse", "SRP053191", "NIH3T3, tunicamycin 135 min against control", by(r"^Tun 135min", r"^control 0min")),
    ("C4", "er_stress", "human", "SRP115217", "normal human astrocytes, tunicamycin against vehicle", by(r"^NHA_Tun_", r"^NHA_DMSO_")),
    ("C5", "glucocorticoid", "human", "SRP033351", "airway smooth muscle cells of four donors, dexamethasone against untreated, paired", attr_rule("treatment", r"Dexamethasone", r"Untreated", block="cell line")),
    ("C6", "glucocorticoid", "mouse", "SRP188147", "arcuate nucleus, corticosterone in drinking water for 2 days against vehicle", by(r"^2 Day-Cort", r"^2 Day-Veh")),
    ("C6b", "glucocorticoid", "mouse", "SRP188147", "arcuate nucleus, corticosterone for 4 weeks against vehicle", by(r"^4 Week-Cort", r"^4 Week-Veh")),
    ("C7", "inflammation", "human", "SRP112887", "HEK293, TNF for 3 h against vehicle", by(r"^HEK293_Tnf_Rep", r"^HEK293_Ctrl_Rep")),
    ("C8", "inflammation", "mouse", "SRP066489", "brain cells sorted after injection of lipopolysaccharide against vehicle (block = cell type)", attr_rule("treatment", r"lps", r"vehicle", block="cell type")),
]


def runs(sp, study):
    rows = csv.DictReader(io.TextIOWrapper(gzip.open(f"{RC}/meta/{sp}/{study}.MD.gz", "rb"), encoding="utf-8", errors="replace"), delimiter="\t", quoting=csv.QUOTE_NONE)
    for r in rows:
        a = dict(x.split(";;", 1) for x in (r.get("sample_attributes") or "").split("|") if ";;" in x)
        yield r["external_id"], (r.get("sample_title") or r.get("experiment_title") or ""), a, (r.get("library_strategy") or "")


if __name__ == "__main__":
    out = []
    for cid, cls, sp, study, desc, rule in CONTRASTS:
        for run, t, a, strat in runs(sp, study):
            t = re.sub(r"^E-MTAB-\d+:", "", t); g = rule(t, a)
            if g: out.append({"contrast": cid, "class": cls, "species": sp, "study": study, "run": run, "group": g[0], "block": g[1], "unit": g[2] or run, "title": t, "description": desc})
    D = pd.DataFrame(out).sort_values(["contrast", "group", "block", "unit", "run"]); os.makedirs(f"{cm.OUT}/temperature", exist_ok=True)
    D.to_csv(f"{cm.OUT}/temperature/temperature_contrasts.csv", index=False)
    S = D.groupby(["contrast", "class", "species", "study"], sort=False).apply(lambda d: pd.Series({"high": d[d.group == "high"].unit.nunique(), "low": d[d.group == "low"].unit.nunique(),
                                                                                                  "runs": len(d), "blocks": d.block[d.block != ""].nunique()}))
    print(S.to_string())
