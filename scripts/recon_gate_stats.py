#!/usr/bin/env python3
"""Statistics for recon v1's synthetic gate.

    python3 scripts/recon_gate_stats.py IG_REPORT.json OOD_REPORT.json [--out docs/recon-v1-gate100]

Reads the per-part reports `recon_v1 gate` writes (in-grammar and
out-of-grammar) and writes `OUT-report.{md,json}`, `OUT-parts.csv` (one row
per part), `OUT-dims.csv` (one row per recovered dimension, with σ) and
`OUT-cdf.csv` (worst-dimension error, sorted, per set).

- pass rates at 0.5 mm, 1 mm and topology with Wilson 95% intervals;
- the CDF of the worst-dimension error (wrong topology counts as ∞);
- |error| by feature kind and parameter;
- wrong topology by kind (missed / extra / swapped feature, corner) and
  height trades (plate height against a boss's, opposite signs);
- seconds per part;
- σ calibration: coverage of |error| ≤ kσ at k = 1, 2 for the judge's σ;
  a scale c fitted on the even seeds (the 68.27th percentile of |e|/σ) and
  a scale-plus-floor σ' = √((cσ)² + b²) fitted by maximum likelihood, both validated
  on the odd seeds. Standard library only.
"""

import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict

Z = 1.959963984540054
P1 = math.erf(1 / math.sqrt(2))  # 0.6827
P2 = math.erf(2 / math.sqrt(2))  # 0.9545


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def fmt_rate(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def num(x):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.3f}"


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = q * (len(xs) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def feats(text):
    """Corner kind and the multiset of feature signatures of a program text."""
    corner, out = "sharp", Counter()
    for line in text.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "base":
            if len(w) > 4:
                corner = w[4]
        elif w[0] in ("linear", "circular"):
            out[f"{w[0]}×{w[1]}"] += 1
        elif w[0] != "pose":
            out[w[0]] += 1
    return corner, out


def topo_failure(p):
    if p.get("error"):
        return ["no result"]
    tc, tf = feats(p["truth"])
    rc, rf = feats(p["recovered"])
    modes = []
    if tc != rc:
        modes.append(f"corner {tc}→{rc}")
    miss = tf - rf
    extra = rf - tf
    m, e = sorted(miss.elements()), sorted(extra.elements())
    while m and e:
        modes.append(f"{m.pop(0)}→{e.pop(0)}")
    modes += [f"missed {x}" for x in m]
    modes += [f"extra {x}" for x in e]
    return modes or ["same features, different canonical form"]


def height_trade(p):
    """Plate height and a boss height wrong in opposite directions, each by
    > 0.2 mm, their sum nearer right than either (the boss's top held)."""
    d = {x["name"]: x for x in p.get("dims", [])}
    h = d.get("base.h")
    if not h:
        return False
    for x in p["dims"]:
        if x["name"].endswith(".bh"):
            a, b = h["signed"], x["signed"]
            if abs(a) > 0.2 and abs(b) > 0.2 and a * b < 0 and abs(a + b) < 0.5 * (abs(a) + abs(b)):
                return True
    return False


def param_class(name):
    p = name.split(".")[-1]
    return {
        "w": "w/d", "d": "w/d", "h": "height", "fillet": "corner", "chamfer": "corner",
        "x": "position", "y": "position", "dx": "pitch", "dy": "pitch",
        "r": "radius", "cr": "radius", "rad": "radius", "len": "length",
        "cd": "depth", "bh": "depth", "phase": "phase (arc mm)",
    }.get(p, p)


def coverage(pairs, f):
    n = len(pairs)
    k1 = sum(1 for e, s in pairs if e <= f(s))
    k2 = sum(1 for e, s in pairs if e <= 2 * f(s))
    return n, k1, k2


def fit_scale(pairs):
    return quantile([e / s for e, s in pairs], P1)


def fit_scale_floor(pairs):
    """σ' = √((cσ)² + b²) by maximum likelihood: each error e ~ N(0, σ'²),
    a log grid over c and b refined twice around the best."""
    def nll(c, b):
        return sum(math.log(v) + e * e / v for e, s in pairs for v in [(c * s) ** 2 + b * b + 1e-12])
    cs = [10 ** (k / 20) for k in range(-40, 61)]
    bs = [0.0] + [10 ** (k / 20) for k in range(-80, 1)]
    best = min(((nll(c, b), c, b) for c in cs for b in bs))
    for _ in range(2):
        _, c0, b0 = best
        cs = [c0 * 10 ** (k / 200) for k in range(-10, 11)]
        bs = [max(0.0, b0 * 10 ** (k / 200)) for k in range(-10, 11)] if b0 > 0 else [0.0]
        best = min(((nll(c, b), c, b) for c in cs for b in bs))
    return best[1], best[2]


def fit_class_floor(rows):
    """σ' = √((cσ)² + b_k²), b_k per parameter class k: for each c on a grid,
    each b_k puts 68.27% of class k's errors inside 1σ'; c is the grid value
    whose 1σ' and 2σ' coverage (all classes) miss 68.27% and 95.45% least.
    `rows` are (class, |e|, σ)."""
    classes = sorted({k for k, _, _ in rows})
    best = None
    for c in [i * 0.5 for i in range(0, 41)]:
        b = {}
        for k in classes:
            P = [(e, s) for kk, e, s in rows if kk == k]
            lo, hi = 0.0, 20.0
            for _ in range(60):
                m = (lo + hi) / 2
                if sum(e <= math.hypot(c * s, m) for e, s in P) / len(P) < P1:
                    lo = m
                else:
                    hi = m
            b[k] = hi
        c1 = sum(e <= math.hypot(c * s, b[k]) for k, e, s in rows) / len(rows)
        c2 = sum(e <= 2 * math.hypot(c * s, b[k]) for k, e, s in rows) / len(rows)
        cost = abs(c1 - P1) + abs(c2 - P2)
        if best is None or cost < best[0] - 1e-12:
            best = (cost, c, b)
    return best[1], best[2]


def main():
    args = sys.argv[1:]
    out = "docs/recon-v1-gate100"
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i : i + 2]
    sets = {}
    for path, name in zip(args, ["in-grammar", "out-of-grammar"]):
        sets[name] = json.load(open(path))
    allp = [p for v in sets.values() for p in v]
    sets["all"] = allp
    R = {"sets": {}, "calibration": {}}
    md = []

    # Pass rates.
    md.append("## Pass rates (Wilson 95% intervals)\n")
    md.append("| set | n | ≤ 0.5 mm | ≤ 1 mm | topology | ≤ 1 mm given topology |\n|---|---|---|---|---|---|")
    for name, ps in sets.items():
        n = len(ps)
        k05 = sum(p["pass_05"] for p in ps)
        k1 = sum(p["pass_1"] for p in ps)
        kt = sum(p["topology_ok"] for p in ps)
        R["sets"][name] = {
            "n": n,
            "pass_05": dict(zip(["k", "p", "lo", "hi"], [k05, *wilson(k05, n)])),
            "pass_1": dict(zip(["k", "p", "lo", "hi"], [k1, *wilson(k1, n)])),
            "topology": dict(zip(["k", "p", "lo", "hi"], [kt, *wilson(kt, n)])),
            "pass_1_given_topology": dict(zip(["k", "n", "p", "lo", "hi"], [k1, kt, *wilson(k1, kt)])),
        }
        md.append(f"| {name} | {n} | {fmt_rate(k05, n)} | {fmt_rate(k1, n)} | {fmt_rate(kt, n)} | {fmt_rate(k1, kt)} |")
    ood = sets.get("out-of-grammar", [])
    if ood:
        md.append("\nOut of grammar, by kind:\n")
        md.append("| kind | n | ≤ 0.5 mm | ≤ 1 mm | topology |\n|---|---|---|---|---|")
        kinds = sorted({p.get("ood") or "?" for p in ood})
        R["ood_kinds"] = {}
        for k in kinds:
            ps = [p for p in ood if (p.get("ood") or "?") == k]
            n = len(ps)
            a, b, c = (sum(p[f] for p in ps) for f in ("pass_05", "pass_1", "topology_ok"))
            R["ood_kinds"][k] = {"n": n, "pass_05": a, "pass_1": b, "topology": c}
            md.append(f"| {k} | {n} | {a} | {b} | {c} |")

    # CDF of the worst-dimension error.
    md.append("\n## Worst-dimension error\n")
    md.append("Fraction of parts whose worst recovered dimension is within t (wrong topology counts as a miss).\n")
    ts = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    md.append("| set | " + " | ".join(f"{t} mm" for t in ts) + " | median (topology ok) | p90 (topology ok) |")
    md.append("|---|" + "---|" * (len(ts) + 2))
    cdf_rows = []
    R["cdf"] = {}
    for name, ps in sets.items():
        worst = sorted(p["max_error_mm"] if p["max_error_mm"] is not None else math.inf for p in ps)
        fin = [w for w in worst if math.isfinite(w)]
        R["cdf"][name] = {str(t): sum(w <= t for w in worst) / len(worst) for t in ts}
        R["cdf"][name]["median_topology_ok"] = quantile(fin, 0.5)
        R["cdf"][name]["p90_topology_ok"] = quantile(fin, 0.9)
        md.append(
            f"| {name} | "
            + " | ".join(f"{100 * sum(w <= t for w in worst) / len(worst):.0f}%" for t in ts)
            + f" | {quantile(fin, 0.5):.3f} | {quantile(fin, 0.9):.3f} |"
        )
        for i, w in enumerate(worst):
            cdf_rows.append([name, f"{w:.4f}" if math.isfinite(w) else "inf", f"{(i + 1) / len(worst):.4f}"])

    # Per feature kind.
    md.append("\n## |error| by feature and parameter (correct-topology parts, all sets)\n")
    md.append("| feature | parameter | n | median mm | p90 mm | max mm | > 0.5 mm |\n|---|---|---|---|---|---|---|")
    groups = defaultdict(list)
    for p in allp:
        for d in p.get("dims", []):
            groups[(d["kind"], param_class(d["name"]))].append(d["err"])
    R["by_feature"] = []
    for (k, c), es in sorted(groups.items()):
        row = {"kind": k, "param": c, "n": len(es), "median": quantile(es, 0.5), "p90": quantile(es, 0.9), "max": max(es), "over_05": sum(e > 0.5 for e in es)}
        R["by_feature"].append(row)
        md.append(f"| {k} | {c} | {len(es)} | {row['median']:.3f} | {row['p90']:.3f} | {row['max']:.3f} | {row['over_05']} |")
    # Which dimension is the worst on parts that miss 1 mm with the right topology.
    worst_names = Counter()
    for p in allp:
        if p["topology_ok"] and not p["pass_1"] and p.get("dims"):
            d = max(p["dims"], key=lambda x: x["err"])
            worst_names[(d["kind"], param_class(d["name"]))] += 1

    # Failure modes.
    md.append("\n## Failure modes\n")
    modes = Counter()
    per_part = []
    for p in allp:
        if not p["topology_ok"]:
            ms = topo_failure(p)
            modes.update(ms)
            per_part.append((p["seed"], p.get("ood") or "", "; ".join(ms)))
    R["topology_failures"] = dict(modes.most_common())
    R["topology_failures_by_part"] = [{"seed": s, "ood": o, "modes": m} for s, o, m in per_part]
    md.append("Wrong topology, by kind (a part can show more than one):\n")
    md.append("| mode | parts |\n|---|---|")
    for m, c in modes.most_common():
        md.append(f"| {m} | {c} |")
    trades = [p for p in allp if p["topology_ok"] and height_trade(p)]
    R["height_trades"] = [{"seed": p["seed"], "pass_1": p["pass_1"], "h": next(d["signed"] for d in p["dims"] if d["name"] == "base.h")} for p in trades]
    md.append(
        f"\nHeight trades (plate height and a boss's off by > 0.2 mm in opposite directions, the boss top held): "
        f"{len(trades)} of {sum(p['topology_ok'] for p in allp)} correct-topology parts"
        + (f" (seeds {', '.join(str(p['seed']) for p in trades)}); {sum(not p['pass_1'] for p in trades)} of them miss 1 mm." if trades else ".")
    )
    hs = [d["signed"] for p in allp for d in p.get("dims", []) if d["name"] == "base.h"]
    if hs:
        R["base_h_signed"] = {"n": len(hs), "mean": statistics.mean(hs), "median": quantile(hs, 0.5), "frac_negative": sum(h < 0 for h in hs) / len(hs)}
        md.append(
            f"Plate height bias: mean {statistics.mean(hs):+.3f} mm, median {quantile(hs, 0.5):+.3f} mm, "
            f"{100 * sum(h < 0 for h in hs) / len(hs):.0f}% recovered low (n = {len(hs)})."
        )
    md.append("\nCorrect topology but over 1 mm, the worst dimension:\n")
    md.append("| feature | parameter | parts |\n|---|---|---|")
    for (k, c), n in worst_names.most_common():
        md.append(f"| {k} | {c} | {n} |")
    R["over_1mm_worst_dimension"] = [{"kind": k, "param": c, "parts": n} for (k, c), n in worst_names.most_common()]

    # Time.
    secs = [p["seconds"] for p in allp]
    R["seconds"] = {"median": quantile(secs, 0.5), "mean": statistics.mean(secs), "p90": quantile(secs, 0.9), "max": max(secs), "total_h": sum(secs) / 3600}
    md.append(
        f"\n## Time\n\nSeconds per part (3 views): median {R['seconds']['median']:.0f}, mean {R['seconds']['mean']:.0f}, "
        f"p90 {R['seconds']['p90']:.0f}, max {R['seconds']['max']:.0f}; {R['seconds']['total_h']:.1f} h in all."
    )

    # σ calibration.
    pairs = [(p["seed"], d) for p in allp for d in p.get("dims", []) if d.get("sigma") and d["sigma"] > 0]
    A = [(d["err"], d["sigma"]) for s, d in pairs if s % 2 == 0]
    B = [(d["err"], d["sigma"]) for s, d in pairs if s % 2 == 1]
    Aparts = sorted({s for s, _ in pairs if s % 2 == 0})
    c = fit_scale(A)
    cf, bf = fit_scale_floor(A)
    Ac = [(param_class(d["name"]), d["err"], d["sigma"]) for s_, d in pairs if s_ % 2 == 0]
    Bc = [(param_class(d["name"]), d["err"], d["sigma"]) for s_, d in pairs if s_ % 2 == 1]
    cc, bk = fit_class_floor(Ac)
    fk = lambda k, s: math.hypot(cc * s, bk.get(k, max(bk.values())))
    # The 95% multiplier each model needs on the fitting split (the errors
    # are heavier-tailed than a Gaussian, so 2σ' is not 95%).
    k95_scaled = quantile([e / (c * s) for e, s in A], 0.95)
    k95_class = quantile([e / fk(k, s) for k, e, s in Ac], 0.95)
    rank = lambda x: {v: i for i, v in enumerate(sorted(range(len(x)), key=lambda i: x[i]))}
    ea, sa = [e for e, _ in A + B], [s for _, s in A + B]
    re_, rs_ = rank(ea), rank(sa)
    mm_ = (len(ea) - 1) / 2
    spearman = sum((re_[i] - mm_) * (rs_[i] - mm_) for i in range(len(ea))) / sum((re_[i] - mm_) ** 2 for i in range(len(ea)))
    # Bootstrap the scale over parts of the fitting split.
    rng = random.Random(1)
    byp = defaultdict(list)
    for s, d in pairs:
        if s % 2 == 0:
            byp[s].append((d["err"], d["sigma"]))
    boots = []
    for _ in range(400):
        smp = [x for s in (rng.choice(Aparts) for _ in Aparts) for x in byp[s]]
        boots.append(fit_scale(smp))
    cal = {
        "n_dims": {"fit (even seeds)": len(A), "validate (odd seeds)": len(B)},
        "median_ratio_err_over_sigma": quantile([e / s for e, s in A + B], 0.5),
        "scale": {"c": c, "c_95": [quantile(boots, 0.025), quantile(boots, 0.975)]},
        "scale_floor_ml": {"c": cf, "b_mm": bf},
        "class_floor": {"c": cc, "b_mm": bk, "k95": k95_class},
        "scale_k95": k95_scaled,
        "spearman_err_sigma": spearman,
        "coverage": {},
    }
    md.append("\n## σ calibration\n")
    md.append(
        f"Every recovered dimension on a correct-topology part against the σ the judge reports for it "
        f"(√ of F⁻¹'s diagonal, with v1's correlated-residual scaling of σ_n already in). "
        f"Fit on the even seeds ({len(A)} dimensions), validated on the odd ({len(B)}).\n"
    )
    md.append(f"Median |error| / σ: {cal['median_ratio_err_over_sigma']:.1f}. Spearman rank correlation of |error| with σ: {spearman:+.2f}.\n")
    md.append("| σ | split | n | within 1σ | within 2σ |\n|---|---|---|---|---|")
    models = {
        "judge (raw)": lambda s: s,
        f"scaled, c = {c:.1f}": lambda s: c * s,
        f"scaled + floor (Gaussian ML), c = {cf:.1f}, b = {bf:.3f} mm": lambda s: math.hypot(cf * s, bf),
    }
    for mname, f in models.items():
        cal["coverage"][mname] = {}
        for sname, ps in (("fit", A), ("validate", B)):
            n, k1, k2 = coverage(ps, f)
            cal["coverage"][mname][sname] = {"n": n, "k1": k1, "k2": k2, "p1": k1 / n if n else None, "p2": k2 / n if n else None}
            md.append(f"| {mname} | {sname} | {n} | {fmt_rate(k1, n)} | {fmt_rate(k2, n)} |")
    cal["coverage"]["class floor"] = {}
    for sname, ps in (("fit", Ac), ("validate", Bc)):
        n = len(ps)
        k1 = sum(e <= fk(k, s) for k, e, s in ps)
        k2 = sum(e <= 2 * fk(k, s) for k, e, s in ps)
        k9 = sum(e <= k95_class * fk(k, s) for k, e, s in ps)
        cal["coverage"]["class floor"][sname] = {"n": n, "k1": k1, "k2": k2, "k95": k9}
        md.append(f"| per-class floor, c = {cc:.1f} | {sname} | {n} | {fmt_rate(k1, n)} | {fmt_rate(k2, n)} |")
    md.append("\nPer-class floors b (mm): " + ", ".join(f"{k} {v:.3f}" for k, v in bk.items()) + ".")
    for sname, ps in (("fit", Ac), ("validate", Bc)):
        n = len(ps)
        k9 = sum(e <= k95_class * fk(k, s) for k, e, s in ps)
        k9s = sum(e <= k95_scaled * c * s for _, e, s in ps)
        md.append(f"95% intervals with the fitted multiplier ({sname}): scaled ±{k95_scaled:.2f}σ' {fmt_rate(k9s, n)}; per-class ±{k95_class:.2f}σ' {fmt_rate(k9, n)}.")
    md.append(f"\nTarget: 68% and 95%. Scale c bootstrap 95% over fitting parts: [{cal['scale']['c_95'][0]:.1f}, {cal['scale']['c_95'][1]:.1f}].")
    md.append("Dimensions of one part share a fit, so the intervals on coverage are narrower than the evidence; read them as per-dimension rates.")
    # Per parameter class on the validation split, after each correction.
    md.append("\nValidation coverage at 1σ / 2σ by parameter (corrected σ):\n")
    md.append("| parameter | n | scaled | per-class floor |\n|---|---|---|---|")
    byc = defaultdict(list)
    for s, d in pairs:
        if s % 2 == 1:
            byc[param_class(d["name"])].append((d["err"], d["sigma"]))
    cal["validate_by_param"] = {}
    for k, ps in sorted(byc.items()):
        n, a1, a2 = coverage(ps, lambda s: c * s)
        _, b1, b2 = coverage(ps, lambda s, k=k: fk(k, s))
        cal["validate_by_param"][k] = {"n": n, "scaled": [a1 / n, a2 / n], "class_floor": [b1 / n, b2 / n]}
        md.append(f"| {k} | {n} | {100 * a1 / n:.0f}% / {100 * a2 / n:.0f}% | {100 * b1 / n:.0f}% / {100 * b2 / n:.0f}% |")
    R["calibration"] = cal

    open(out + "-report.json", "w").write(json.dumps(R, indent=1, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else x))
    open(out + "-body.md", "w").write("\n".join(md) + "\n")
    with open(out + "-parts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "seed", "ood_kind", "topology_ok", "max_error_mm", "pass_05", "pass_1", "seconds", "focal_err_pct", "tag_rms_px", "truth", "recovered"])
        for name in ("in-grammar", "out-of-grammar"):
            for p in sets.get(name, []):
                w.writerow([name, p["seed"], p.get("ood") or "", int(p["topology_ok"]), "" if p["max_error_mm"] is None else f"{p['max_error_mm']:.4f}", int(p["pass_05"]), int(p["pass_1"]), f"{p['seconds']:.1f}", num(p['focal_err_pct']), num(p['tag_rms_px']), p["truth"].replace("\n", "; "), p["recovered"].replace("\n", "; ")])
    with open(out + "-dims.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "seed", "split", "name", "kind", "param", "err_mm", "signed_mm", "sigma_mm", "sigma_scaled_mm", "sigma_class_floor_mm"])
        for name in ("in-grammar", "out-of-grammar"):
            for p in sets.get(name, []):
                for d in p.get("dims", []):
                    s = d.get("sigma")
                    w.writerow([name, p["seed"], "fit" if p["seed"] % 2 == 0 else "validate", d["name"], d["kind"], param_class(d["name"]), f"{d['err']:.4f}", f"{d['signed']:.4f}", "" if s is None else f"{s:.5f}", "" if s is None else f"{c * s:.4f}", "" if s is None else f"{fk(param_class(d['name']), s):.4f}"])
    with open(out + "-cdf.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "worst_error_mm", "fraction"])
        w.writerows(cdf_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
