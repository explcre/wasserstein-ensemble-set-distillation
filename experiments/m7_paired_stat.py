#!/usr/bin/env python3
"""Committed paired significance aggregator for the m7 single-cell head-to-head (§6fw issue 5).

Reads per-seed cell-eval agg_results.csv for two arms under a run root and emits the paired t-test on the
per-seed metric gap. Replaces the ad-hoc "read across seeds by hand" that produced the +0.198/t=3.62 claim,
so the headline stat is reproducible from committed code + on-disk artifacts.

Usage:
  python m7_paired_stat.py --root $SSD/m7_inductive --glob 'inductive_state_xs_seed*' \
      --arm_a distilled --arm_b realtrain --metric pearson_delta
"""
import argparse, glob, os, csv, math, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "c2s_distill"))
import protocol as PROTO  # §6gz-trainfull: DROP undertrained/non-production runs before quoting (H3)


def read_metric(agg_csv, metric, stat="mean"):
    """Return `metric`'s aggregate from a cell-eval agg_results.csv.

    cell-eval layout: header row = ['statistic', <metric names...>]; data rows keyed by the first column
    (count, null_count, MEAN, std, min, 25%, 50%, 75%, max). We want the `mean` row's metric column.
    Falls back to a metric-name-keyed row layout for other agg files.
    """
    with open(agg_csv) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    if header and header[0] == "statistic" and metric in header:
        col = header.index(metric)
        for r in rows[1:]:
            if r and r[0] == stat:
                return float(r[col])
        raise KeyError(f"stat row {stat!r} not in {agg_csv}")
    # fallback: metric-name-keyed rows
    for r in rows:
        if r and r[0] == metric:
            return float(r[1])
    raise KeyError(f"{metric} not in {agg_csv}")


def paired_t(diffs):
    n = len(diffs); m = sum(diffs) / n
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (n - 1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    t = m / se if se else float("nan")
    return m, sd, t, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--glob", required=True, help="per-seed run-dir glob under root")
    ap.add_argument("--arm_a", default="distilled")
    ap.add_argument("--arm_b", default="realtrain")
    ap.add_argument("--metric", default="pearson_delta")
    a = ap.parse_args()
    diffs, rows = [], []
    for d in sorted(glob.glob(os.path.join(a.root, a.glob))):
        fa = os.path.join(d, "celleval", a.arm_a, "agg_results.csv")
        fb = os.path.join(d, "celleval", a.arm_b, "agg_results.csv")
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        ok, why = PROTO.run_reportable(d)       # §6gz-trainfull H3: the receipt is READ, not merely written
        if ok is False:                         # HAS a receipt but undertrained / non-production -> DROP
            print(f"  [protocol] SKIP {os.path.basename(d)}: {why}", file=sys.stderr); continue
        if ok is None:                          # legacy dir with no receipt -> WARN but include (uncertified)
            print(f"  [protocol] WARN {os.path.basename(d)}: {why} (including)", file=sys.stderr)
        va, vb = read_metric(fa, a.metric), read_metric(fb, a.metric)
        diffs.append(va - vb); rows.append((os.path.basename(d), va, vb, va - vb))
    if not diffs:
        raise SystemExit(f"no paired seeds found under {a.root}/{a.glob}")
    for name, va, vb, dd in rows:
        print(f"  {name:34s} {a.arm_a}={va:+.4f} {a.arm_b}={vb:+.4f} gap={dd:+.4f}")
    m, sd, t, n = paired_t(diffs)
    print(f"\n{a.metric}: {a.arm_a} - {a.arm_b} = {m:+.4f} ± {sd:.4f} (n={n}, paired t={t:.2f})")


if __name__ == "__main__":
    main()
