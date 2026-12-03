"""How the dementia association of the response divides between the person-level axis and the rest (exploratory).

Added after gtex_reverse.py (see CHANGELOG.md). A covariate that goes with the response lowers the partial
correlation of the response with dementia whether or not it has anything of its own to do with dementia, so
the fall from 0.38 to 0.23 has to be read against what the overlap alone predicts.
Method (on ranks, residualized on the covariate set, as cm.partial_spearman): the response is split by least
  squares into the part predicted by the axis score(s) and the rest. The partial correlation of the response
  with dementia is then the sum of two contributions, one from each part (an exact split). Reported with it:
  the share of the response variance in the axis part, and the contributions expected under three readings:
  'separate' (the axis part has no relation to dementia), 'proportional' (dementia goes with the response as
  a whole and the axis has nothing of its own; contribution = variance share times the correlation) and
  'axis only' (the rest has no relation to dementia). Donor bootstrap for the two contributions and for the
  excess of the axis contribution over its proportional value.
Inputs: gtex/gtex_reverse_donor.csv, systemic_state/systemic_state_donor.csv, donors.
Output: gtex/gtex_axis_share.json.
"""
import sys, json
import numpy as np, pandas as pd
import common as cm

NBOOT = 5000
MARK4 = ["CIRBP", "heat_shock", "osmotic", "glucocorticoid"]


def split(R, D, S, Z):
    """Contributions of the axis part and of the rest to the partial correlation of R with D given Z."""
    rz = cm._rank(Z); e = lambda v: cm.resid(cm._rank(v), rz)
    eR = e(R)[:, 0]; eD = e(D)[:, 0]; eS = e(S)
    rest = cm.resid(eR[:, None], eS)[:, 0]; fit = eR - rest
    den = np.sqrt((eR ** 2).sum() * (eD ** 2).sum())
    a = float((fit * eD).sum() / den); b = float((rest * eD).sum() / den)
    v = float((fit ** 2).sum() / (eR ** 2).sum())
    eDs = cm.resid(eD[:, None], eS)[:, 0]
    return a, b, v, float(np.corrcoef(rest, eDs)[0, 1]), float(np.corrcoef(fit, eD)[0, 1])


if __name__ == "__main__":
    out = f"{cm.OUT}/gtex"; rng = np.random.default_rng(cm.SEED + 24)
    C = pd.read_csv(f"{out}/gtex_reverse_donor.csv", index_col=0); M = pd.read_csv(f"{cm.OUT}/systemic_state/systemic_state_donor.csv", index_col=0)
    don = cm.load_donors(); R = C["R"]
    scores = {k: C[[k]] for k in C.columns if k != "R"}
    scores["sea_ad_cirbp"] = M[["CIRBP"]]; scores["sea_ad_four_markers"] = M[MARK4]
    res = {}
    for nm, cv in cm.COVSETS.items():
        res[nm] = {}
        for k, S in scores.items():
            d = pd.concat([S, R.rename("R"), don[["dementia"] + cv]], axis=1).dropna(); sc = list(S.columns)
            f = lambda x: split(x.R.values, x.dementia.values, x[sc].values, x[cv].values)
            a, b, v, r_rest, r_axis = f(d); r = a + b
            B = []
            for _ in range(NBOOT):
                x = d.iloc[rng.integers(0, len(d), len(d))]
                if x.dementia.nunique() < 2: continue
                B.append(f(x)[:3])
            B = np.array(B); q = lambda z: [float(t) for t in np.quantile(z, [.025, .975])]
            res[nm][k] = {"n": int(len(d)), "response_dementia": r, "variance_share_of_axis_part": v,
                          "contribution_axis_part": a, "contribution_rest": b, "share_of_association_in_axis_part": a / r,
                          "contribution_axis_part_ci95": q(B[:, 0]), "contribution_rest_ci95": q(B[:, 1]),
                          "excess_of_axis_part_over_proportional": a - v * r, "excess_ci95": q(B[:, 0] - B[:, 2] * (B[:, 0] + B[:, 1])),
                          "bootstrap_share_with_axis_contribution_at_or_below_0": float((B[:, 0] <= 0).mean()),
                          "bootstrap_share_with_rest_contribution_at_or_below_0": float((B[:, 1] <= 0).mean()),
                          "axis_part_dementia": r_axis, "response_dementia_given_axis": r_rest,
                          "expected_response_dementia_given_axis": {"separate": float(min(1.0, r / np.sqrt(1 - v))), "proportional": float(r * np.sqrt(1 - v) / np.sqrt(1 - v * r * r)), "axis_only": 0.0},
                          "expected_axis_part_dementia": {"separate": 0.0, "proportional": float(np.sqrt(v) * r), "axis_only": float(min(1.0, r / np.sqrt(v)))}}
            e = res[nm][k]
            print(nm, k, "r", round(r, 3), "= axis", round(a, 3), e["contribution_axis_part_ci95"], "+ rest", round(b, 3), e["contribution_rest_ci95"], "| variance share", round(v, 3),
                  "| given axis", round(r_rest, 3), "expected", {x: round(y, 3) for x, y in e["expected_response_dementia_given_axis"].items()}, flush=True)
    json.dump(res, open(f"{out}/gtex_axis_share.json", "w"), indent=1)
