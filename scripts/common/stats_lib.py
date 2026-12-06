"""Shared statistics for the post hoc sensitivity analyses and the prespecified control families."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.statistics import crossed_interval  # noqa: E402

BOOT_SEED = 20240723
REPS = 2000


def clean_record(run_dir: Path) -> dict:
    rows = [json.loads(x) for x in (run_dir / "locked_test_metrics.jsonl").read_text().splitlines() if x.strip()]
    clean = [r for r in rows if r.get("condition") == "clean"]
    if len(clean) != 1:
        raise RuntimeError(f"{run_dir}: {len(clean)} clean records")
    return clean[0]


def condition_records(run_dir: Path, condition: str, severity: float) -> dict[int, dict]:
    rows = [json.loads(x) for x in (run_dir / "locked_test_metrics.jsonl").read_text().splitlines() if x.strip()]
    out = {}
    for r in rows:
        if r.get("condition") == condition and math.isclose(float(r.get("severity", 0.0)), float(severity), abs_tol=1e-12):
            out[int(r.get("draw", 0))] = r
    return out


def per_sample(run_dir: Path, record: dict) -> list[dict]:
    path = Path(record["per_sample_path"])
    path = path if path.is_absolute() else run_dir / path.name
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def seed_ci(values: list[float]) -> tuple[float, float]:
    rows = [{"seed": i, "draw": 0, "v": float(v)} for i, v in enumerate(values)]
    return crossed_interval(rows, "v", seed=BOOT_SEED, replicates=REPS)


def paired_t(d: np.ndarray, alternative: str) -> dict:
    n = len(d)
    mean, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    if sd == 0:
        t = math.copysign(math.inf, mean) if mean else 0.0
        p = 0.0 if (alternative == "greater" and mean > 0) or (alternative == "two-sided" and mean != 0) else 1.0
    else:
        res = stats.ttest_1samp(d, 0.0, alternative=alternative)
        t, p = float(res.statistic), float(res.pvalue)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "t": t, "p": p, "t_ci": [mean - half, mean + half]}


def dz_ci(d: np.ndarray) -> dict:
    """Cohen d_z = mean/sd with a noncentral-t 95% CI (Steiger & Fouladi inversion)."""
    n = len(d)
    sd = float(np.std(d, ddof=1))
    if sd == 0:
        return {"dz": math.inf, "dz_ci": [math.inf, math.inf]}
    t_obs = float(np.mean(d)) / (sd / math.sqrt(n))
    df = n - 1

    def cdf(nc):
        # scipy returns nan far in the tails (e.g. nc << t_obs); the cdf is then 1 (or 0 for nc >> t_obs)
        v = float(stats.nct.cdf(t_obs, df, nc))
        if not math.isfinite(v):
            v = 1.0 if nc < t_obs else 0.0
        return v

    def solve(target):
        lo, hi = t_obs - 100.0, t_obs + 100.0
        f = lambda nc: cdf(nc) - target
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            return math.nan
        for _ in range(200):
            mid = (lo + hi) / 2
            fm = f(mid)
            if fm * flo > 0:
                lo, flo = mid, fm
            else:
                hi = mid
        return (lo + hi) / 2

    nc_lo, nc_hi = solve(0.975), solve(0.025)
    return {"dz": t_obs / math.sqrt(n), "dz_ci": [nc_lo / math.sqrt(n), nc_hi / math.sqrt(n)]}


def exact_signed_rank(values: list[float]) -> dict:
    nz = np.asarray([v for v in values if abs(v) > 1e-15], dtype=float)
    n = len(nz)
    if n == 0:
        return {"p_greater": 1.0, "p_two_sided": 1.0}
    a = np.abs(nz)
    order = np.argsort(a, kind="stable")
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(a[order[j]] - a[order[i]]) <= 1e-15:
            j += 1
        ranks[order[i:j]] = ((i + 1) + j) / 2
        i = j
    w = ranks[nz > 0].sum()
    total = ranks.sum()
    poss = np.array([sum(ranks[k] for k in range(n) if m & (1 << k)) for m in range(1 << n)])
    return {"p_greater": float(np.mean(poss >= w - 1e-15)),
            "p_two_sided": float(min(1.0, np.mean(np.abs(poss - total / 2) >= abs(w - total / 2) - 1e-15)))}


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    out = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        out[i] = running
    return out


def macro_f1(labels: np.ndarray, preds: np.ndarray, k: int) -> float:
    cm = np.zeros((k, k))
    np.add.at(cm, (labels, preds), 1)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float(f1.mean())


def crossed_example_bootstrap(labels: np.ndarray, left: np.ndarray, right: np.ndarray, k: int,
                              reps: int = REPS, seed: int = BOOT_SEED) -> dict:
    """labels: (n,), left/right: (S, n) predictions of paired seeds. Resample seeds and examples independently
    (crossed), recompute per-seed accuracy and macro-F1 on the resampled examples, average over sampled seeds."""
    rng = np.random.default_rng(seed)
    S, n = left.shape
    acc = np.empty(reps)
    f1 = np.empty(reps)
    for r in range(reps):
        si = rng.integers(S, size=S)
        ei = rng.integers(n, size=n)
        lab = labels[ei]
        da, df = [], []
        for s in si:
            pl, pr = left[s, ei], right[s, ei]
            da.append(np.mean(pl == lab) - np.mean(pr == lab))
            df.append(macro_f1(lab, pl, k) - macro_f1(lab, pr, k))
        acc[r] = 100 * np.mean(da)
        f1[r] = 100 * np.mean(df)
    return {"accuracy_delta_ci": [float(np.quantile(acc, 0.025)), float(np.quantile(acc, 0.975))],
            "macro_f1_delta_ci": [float(np.quantile(f1, 0.025)), float(np.quantile(f1, 0.975))]}


def mcnemar_exact(labels: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict:
    cl, cr = left == labels, right == labels
    b = int(np.sum(cl & ~cr))
    c = int(np.sum(~cl & cr))
    p = float(stats.binomtest(b, b + c, 0.5, alternative="two-sided").pvalue) if b + c else 1.0
    return {"left_only_correct": b, "right_only_correct": c, "p_two_sided": p}


def predictions(run_dirs: list[Path]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels, preds, ids = None, [], None
    for run_dir in run_dirs:
        rows = per_sample(run_dir, clean_record(run_dir))
        rid = [r["sample_id"] for r in rows]
        if ids is None:
            ids = rid
            labels = np.array([int(r["label"]) for r in rows])
        elif rid != ids:
            raise RuntimeError(f"sample order differs in {run_dir}")
        preds.append(np.array([int(r["prediction"]) for r in rows]))
    return labels, np.stack(preds), ids
