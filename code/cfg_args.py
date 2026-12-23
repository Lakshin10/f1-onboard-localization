"""Print bank_align.py eval arguments that re-run ONE alignment setting from a *_best.json (used by v46 / v50)."""
import json
import sys

c = json.load(open(sys.argv[1]))
adm = ",".join(f"{x:g}" for x in c.get("admit", [0.3, 0.5, 0.7, 0.9]))
print(f"--w_apps {c['w_app']:g} --deltas {c['delta']:g} --admit {adm} --blends {c.get('blend', 0.0):g} "
      f"--pblends {c.get('pblend', 0.0):g} --min_round {int(c['round'])}"
      + (f" --w_v {c['w_v']:g}" if c.get("w_v") is not None else "")
      + (f" --sig_h {c['sig_h']:g}" if c.get("sig_h") is not None else ""))
