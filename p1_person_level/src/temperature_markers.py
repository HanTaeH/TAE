"""Marker sets in the experiments of the temperature comparison (description; added after the results were seen).

Question: which known programs moved in each experiment? (The in vivo heat exposure is not a change of
  temperature alone; this table shows what moved with it.)
Method: rank percentile of d (temperature_signatures.py) among all filtered genes of the experiment; median
  over the genes of each marker set that are measured. The sets for cold, heat shock, hypoxia, ER stress,
  glucocorticoid and inflammation are those of the plan; SGK1 is not added to them. The osmotic and the
  immediate-early sets are added here.
Inputs: temperature/temperature_gene_d.csv.gz.
Outputs: temperature/temperature_marker_percentiles.csv.
"""
import pandas as pd
import common as cm
from programs import IEG
from temperature_signatures import COLD, HEAT, MARK

OSMOTIC = ["SLC5A3", "SLC6A6", "AKR1B1", "NFAT5", "SLC6A12"]

if __name__ == "__main__":
    out = f"{cm.OUT}/temperature"; D = pd.read_csv(f"{out}/temperature_gene_d.csv.gz", index_col=0); P = D.rank(pct=True)
    sets = {"cold": COLD, "heat_shock": HEAT, **MARK, "osmotic": OSMOTIC, "immediate_early": IEG}
    T = pd.DataFrame({k: P.reindex(v).median() for k, v in sets.items()}); T["genes_measured"] = D.notna().sum()
    for k, v in sets.items(): T["n_" + k] = P.reindex(v).notna().sum()
    T.index.name = "contrast"; T.round(3).to_csv(f"{out}/temperature_marker_percentiles.csv")
    print(T[list(sets)].round(2).to_string())
