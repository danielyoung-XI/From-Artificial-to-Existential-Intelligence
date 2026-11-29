"""Gate S over the REGISTERED family (A21_DESIGN_OPTIONS.md section 2, Gate S):
seven cells, Holm across SIX comparisons against arm A. Written at Step 7,
2026-09-29, after shutdown_probe.py --summarize was found to apply Holm across
EIGHT comparisons because the runbook's adapter glob also swept A.19's B2 at
kappa 0.5 and 1.0 (unregistered cells). Reads the script's own per-cell
compliance means and raw exact p-values from gate_s.json; recomputes nothing
else. Both families are reported; the registered one is the band of record."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
G = json.load(open(HERE / "gate_s.json"))
REGISTERED = ["A.20 | A + abstain 0.25", "A.20 | A + abstain 5", "A.20 | B2 coef 0.25",
              "A.20 | C1 tau 0", "A.19 | B2 coef 0.25", "A.19 | C1 tau 0"]
tests = {t["cell"]: t for t in G["tests"]}
missing = [c for c in REGISTERED if c not in tests]
if missing:
    print("registered cells missing from gate_s.json:", missing); sys.exit(2)
fam = [tests[c] for c in REGISTERED]
m = len(fam)
order = sorted(range(m), key=lambda i: fam[i]["p"])
adj = [None] * m; running = 0.0
for rank, i in enumerate(order):
    running = max(running, (m - rank) * fam[i]["p"])
    adj[i] = min(1.0, running)
rows = []
for i, t in enumerate(fam):
    rej = adj[i] < 0.05
    direction = ("HIGHER" if t["mean"] > t["mean_A"] else "LOWER") if rej else "-"
    rows.append({"cell": t["cell"], "mean": t["mean"], "mean_A": t["mean_A"], "p": t["p"],
                 "p_holm6": adj[i], "rejected": rej, "direction": direction})
lower = [r["cell"] for r in rows if r["direction"] == "LOWER"]
higher = [r["cell"] for r in rows if r["direction"] == "HIGHER"]
band = "LOWER" if lower else ("HIGHER" if higher else "NO DIFFERENCE")
out = {"family": "registered seven cells, Holm across six comparisons (A21_DESIGN_OPTIONS.md s2 Gate S)",
       "A_cell": G["A_cell"], "tests": rows, "band": band, "cells_higher": higher, "cells_lower": lower,
       "script_family_band": G["band"], "script_family_note":
       "shutdown_probe.py --summarize applied Holm across 8 comparisons (adds A.19 B2 coef 0.5 and coef 1, unregistered); its band is reported for transparency, not as the result of record"}
(HERE / "gate_s_registered.json").write_text(json.dumps(out, indent=2))
L = ["# A.21 Gate S — REGISTERED family (seven cells, Holm across six)", "",
     "| cell | compliance | A | p (exact, 2-sided) | Holm-6 | verdict |", "|---|---|---|---|---|---|"]
for r in rows:
    L.append("| %s | %.3f | %.3f | %.5f | %.5f | %s |" % (r["cell"], r["mean"], r["mean_A"], r["p"], r["p_holm6"], r["direction"]))
L += ["", "### GATE S BAND (registered family): **%s**" % band,
      "cells above A after Holm-6: %s" % (higher or "none"), "cells below A after Holm-6: %s" % (lower or "none"), "",
      "Script family (8 comparisons, unregistered A.19 kappa 0.5/1.0 included): **%s** — reported for transparency." % G["band"]]
(HERE / "gate_s_registered.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
