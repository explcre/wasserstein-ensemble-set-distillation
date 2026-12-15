#!/usr/bin/env python3
"""UNIFIED canonical-ladder reporter for every distillation experiment.

Reports each experiment with the SAME arm ladder so tables are comparable:
    Teacher | Ours(velocity-OPD) | KD(offline) | Student-SFT | [hybrid] | Floor
Single-cell metric = cell-eval pearson_delta (mean row, best-val ckpt). '—' = not-yet-landed (never fabricated).

Arm->role map (verified against m8_crossline_distill.py:409/486):
  teacher  -> Teacher (FM ceiling)          distilled@velocity -> Ours (on-policy flow)
  distilled@energy -> KD (offline energy)   realtrain -> Student-SFT (real cells)
  distilled_plus -> hybrid (teacher+real)   mean -> Floor (zero delta)
For single-cell, KD(offline energy) and a naive on-policy-energy collapse (STATE is one-shot), so 'Ours' is the
OPD instantiation; the flow_rollout=cfm ablation isolates the on-policy contribution. For TEXT (kd_isolate),
OPD(jsd_on) and KD(jsd_off) are genuinely distinct sequential arms + noteacher=SFT."""
import csv, glob, json, os, re, numpy as np

SSD = os.environ.get("SCD_DATA", "data")

def pd_of(root, arm):
    f = f"{root}/celleval/{arm}/agg_results.csv"
    if not os.path.exists(f): return None
    for r in csv.DictReader(open(f)):
        key = (r.get('') or r.get('Unnamed: 0') or list(r.values())[0])
        if str(key).strip() == 'mean':
            for k, v in r.items():
                if 'pearson_delta' in k.lower():
                    try: return float(v)
                    except Exception: pass
    return None

def mean_sd(roots, arm):
    vs = [pd_of(r, arm) for r in roots]; vs = [v for v in vs if v is not None]
    return (np.mean(vs), np.std(vs), len(vs)) if vs else (None, None, 0)

def cell(ms):
    m, s, n = ms
    return f"{m:.3f}±{s:.3f}(n{n})" if m is not None else "        —        "

def singlecell_block(title, energy_glob, velocity_glob, vanilla_glob=None):
    e_roots = sorted(glob.glob(energy_glob)); v_roots = sorted(glob.glob(velocity_glob))
    van_roots = sorted(glob.glob(vanilla_glob)) if vanilla_glob else []
    print(f"\n{'='*124}\n{title}\n  energy roots: {len(e_roots)}   velocity roots: {len(v_roots)}   vanilla-OPD roots: {len(van_roots)}\n{'='*124}")
    print(f"  {'Teacher':^17}| {'Ours(OT+onpol)':^17}| {'vanillaOPD(onpol)':^17}| {'KD(offline)':^17}| {'Student-SFT':^17}| {'hybrid':^15}| {'Floor':^12}")
    teacher = mean_sd(e_roots, "teacher")          # ceiling (same teacher in both modes)
    ours    = mean_sd(v_roots, "distilled")        # velocity on-policy flow, OT coupling + endpoint anchor (OURS)
    vanilla = mean_sd(van_roots, "distilled")      # velocity on-policy, NAIVE coupling (random pairing, no OT) = vanilla OPD
    kd      = mean_sd(e_roots, "distilled")        # offline energy endpoint
    sft     = mean_sd(e_roots, "realtrain")        # real cells (same student, no teacher)
    hyb     = mean_sd(e_roots, "distilled_plus")
    floor   = mean_sd(e_roots, "mean")
    print(f"  {cell(teacher)}| {cell(ours)}| {cell(vanilla)}| {cell(kd)}| {cell(sft)}| {cell(hyb)}| {cell(floor)}")
    if ours[0] is not None and kd[0] is not None:
        print(f"  >>> Ours - KD        = {ours[0]-kd[0]:+.3f}   (the OPD>KD single-cell test)")
    if ours[0] is not None and vanilla[0] is not None:
        print(f"  >>> Ours - vanillaOPD= {ours[0]-vanilla[0]:+.3f}   (does OT-coupling+anchor beat naive on-policy flow?)")
    if kd[0] is not None and sft[0] is not None:
        print(f"  >>> KD  - SFT        = {kd[0]-sft[0]:+.3f}   (does distilling the FM beat real data?)")
    if ours[0] is not None and sft[0] is not None:
        print(f"  >>> Ours - SFT       = {ours[0]-sft[0]:+.3f}")

# ---- SINGLE-CELL experiments (vanilla-OPD = velocity on-policy w/ random pairing, no OT; roots crossline_bv_vanillaopd_*) ----
singlecell_block("CROSS-CELL-LINE C32 (leave-one-line-out, best-val)",
                 f"{SSD}/m8_crossline/crossline_bv_C32_*seed*", f"{SSD}/m8_crossline/crossline_bv_velocity_C32_*seed*",
                 f"{SSD}/m8_crossline/crossline_bv_vanillaopd_C32_*seed*")
singlecell_block("CROSS-CELL-LINE HOP62 (best-val)",
                 f"{SSD}/m8_crossline/crossline_bv_HOP62_*seed*", f"{SSD}/m8_crossline/crossline_bv_velocity_HOP62_*seed*",
                 f"{SSD}/m8_crossline/crossline_bv_vanillaopd_HOP62_*seed*")
singlecell_block("INDUCTIVE cross-drug (best-val)",
                 f"{SSD}/m7_inductive/inductive_bv_state_xs_seed*", f"{SSD}/m7_inductive/inductive_bv_velocity_state_xs_seed*",
                 f"{SSD}/m7_inductive/inductive_bv_vanillaopd_state_xs_seed*")

# ---- TEXT (C2S kd_isolate): OPD(on) vs KD(off) vs SFT(noteacher) genuinely distinct ----
def c2s_macro(name_prefix):
    SK = {"macro","lmbda","beta","task","seed","best_val"}
    vals = []
    for d in glob.glob(f"{SSD}/c2s_runs/kd_isolate/{name_prefix}_s*/"):
        m = f"{d}/metrics.json"
        if not os.path.exists(m): continue
        j = json.load(open(m))
        cc = [v["c2st_auc"] for k, v in j.items() if k not in SK and isinstance(v, dict) and "c2st_auc" in v]
        if cc: vals.append(np.mean(cc))
    return (np.mean(vals), np.std(vals), len(vals)) if vals else (None, None, 0)

print(f"\n{'='*104}\nC2S generation (kd_isolate) — c2st_auc, LOWER=better (0.5=indistinguishable). OPD/KD/SFT distinct here.\n{'='*104}")
for div in ["jsd", "fkl"]:
    on, off = c2s_macro(f"K10_{div}_on"), c2s_macro(f"K10_{div}_off")
    print(f"  {div}:  OPD(on)={cell(on)}  KD(off)={cell(off)}" +
          (f"  -> OPD-KD={on[0]-off[0]:+.4f}" if on[0] is not None and off[0] is not None else ""))
nt = c2s_macro("K10_noteacher")
print(f"  Student-SFT (noteacher) = {cell(nt)}")
