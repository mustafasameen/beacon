"""Noise floor for Harris County: propagate ACS margins of error through the SVI recipe."""
import numpy as np, pandas as pd, requests, json, time


def _get(url, **kw):
    """Retry with backoff. This host intermittently fails DNS resolution outright."""
    last = None
    for attempt in range(5):
        try:
            return requests.get(url, **kw)
        except requests.exceptions.RequestException as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise last
from beacon.stages.s07_measure import jaccard_shift

ROOT = ("https://onemap.cdc.gov/onemapservices/rest/services/SVI/"
        "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/MapServer/2")
flds = [f["name"] for f in _get(ROOT + "?f=json", timeout=60).json()["fields"]]
EPL = sorted(f for f in flds if f.startswith("EPL_"))
VARS = [f[4:] for f in EPL]
need = ["FIPS", "RPL_THEMES", "SPL_THEMES", *EPL] + [f"EP_{v}" for v in VARS if f"EP_{v}" in flds] \
       + [f"E_{v}" for v in VARS if f"E_{v}" in flds] + [f"M_{v}" for v in VARS if f"M_{v}" in flds]
r = _get(ROOT + "/query", timeout=120, params={
    "f": "json", "where": "STCNTY='48201'", "outFields": ",".join(need), "returnGeometry": "false"})
df = pd.DataFrame([a["attributes"] for a in r.json()["features"]])
df = df.replace(-999, np.nan)
print(f"tracts={len(df)}  EPL vars={len(EPL)}")

usable = [v for v in VARS if f"E_{v}" in df and f"M_{v}" in df and f"EP_{v}" in df]
print(f"variables with a matched estimate, margin and percentage: {len(usable)}/{len(VARS)}")

def rank(s):  # CDC uses ascending percentile rank
    return s.rank(pct=True, na_option="keep")

# 1. VALIDITY GATE, in two parts.
#    (a) the recipe: our theme sum must equal CDC's published SPL_THEMES exactly.
#    (b) the ordering: our county-relative rank must order tracts identically to the published
#        national RPL_THEMES. Pearson is deliberately NOT the test here: CDC ranks against all
#        US tracts and we rank within one county, so the two are monotonically related but not
#        equal, and a Pearson check would fail a correct reconstruction. The priority set is a
#        top-k inside the county, so county-relative is the right frame and the orderings agree.
spl = df[EPL].sum(axis=1, skipna=False)
ok_recipe = df["SPL_THEMES"].notna() & spl.notna()
recipe_err = float(np.abs(spl[ok_recipe] - df.loc[ok_recipe, "SPL_THEMES"]).max())
ok = df["RPL_THEMES"].notna() & spl.notna()
rho = spl[ok].rank(pct=True).corr(df.loc[ok, "RPL_THEMES"], method="spearman")
print(f"\nVALIDITY GATE")
print(f"  recipe   sum(EPL_) vs published SPL_THEMES : max abs diff {recipe_err:.8f}")
print(f"  ordering county rank vs published RPL_THEMES: spearman {rho:.6f}")
if recipe_err > 1e-6 or rho < 0.9999:
    print("  reconstruction does not reproduce the published index; floor NOT reported")
    raise SystemExit(0)

# 2. recover each variable's denominator exactly from the published pair: EP = 100*E/D
den = {}
for v in usable:
    e, ep = df[f"E_{v}"], df[f"EP_{v}"]
    d = np.where((ep > 0) & e.notna(), 100.0 * e / ep.replace(0, np.nan), np.nan)
    den[v] = pd.Series(d, index=df.index)

# 3. resample: perturb each estimate inside its own published margin (90% MOE -> SE = MOE/1.645)
rng = np.random.default_rng(20260819)
K = 20
base_top = set(df.loc[rank(spl).nlargest(K).index, "FIPS"])
shifts, changed = [], []
for _ in range(1000):
    epl_draw = {}
    for v in usable:
        se = df[f"M_{v}"] / 1.645
        e_star = np.maximum(df[f"E_{v}"] + rng.normal(0, se.fillna(0)), 0)
        ep_star = 100.0 * e_star / den[v]
        epl_draw[f"EPL_{v}"] = rank(pd.Series(ep_star, index=df.index))
    drawn = pd.DataFrame(epl_draw)
    for c in EPL:                      # variables without a margin stay at their published value
        if c not in drawn: drawn[c] = df[c]
    top = set(df.loc[rank(drawn[EPL].sum(axis=1, skipna=False)).nlargest(K).index, "FIPS"])
    shifts.append(jaccard_shift(base_top, top))
    changed.append(K - len(base_top & top))

s = np.array(shifts); c = np.array(changed)
out = {"k": K, "draws": len(s), "variables_perturbed": len(usable), "variables_total": len(VARS),
       "places_changed": {"mean": float(c.mean()), "median": float(np.median(c)),
                          "p95": float(np.quantile(c, .95)), "max": int(c.max())},
       "jaccard_shift": {"mean": float(s.mean()), "p50": float(np.quantile(s, .5)),
                         "p90": float(np.quantile(s, .9)), "p95": float(np.quantile(s, .95)),
                         "max": float(s.max())},
       "identical_share": float((s == 0).mean())}
print(f"\nNOISE FLOOR (k={K}, {len(s)} draws, {len(usable)} of {len(VARS)} variables perturbed)")
print(f"  places changed : mean {c.mean():.2f}  median {np.median(c):.0f}  p95 {np.quantile(c,.95):.0f}  max {c.max()}")
print(f"  jaccard shift  : median {np.quantile(s,.5):.3f}  p90 {np.quantile(s,.9):.3f}  max {s.max():.3f}")
print(f"  identical to baseline in {100*(s==0).mean():.1f}% of draws")
json.dump(out, open("runs/noise_floor_harris.json", "w"), indent=2)
print("\n-> runs/noise_floor_harris.json")
