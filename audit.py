"""Offline diagnostics for seven-channel action chunks. No simulator required."""
import argparse
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def compare(truth, valid, episode, a, b, prefix=4, draws=2000, seed=7):
    """Pool errors over valid steps. Resample whole episodes in matched pairs."""
    truth, a, b = (np.asarray(x, dtype=np.float64) for x in (truth, a, b))
    valid, episode = np.asarray(valid), np.asarray(episode)
    if truth.ndim != 3 or truth.shape[-1] != 7 or truth.shape != a.shape or a.shape != b.shape:
        raise ValueError("expected matching [windows, horizon, 7] arrays")
    n, h, _ = truth.shape
    if valid.shape != (n, h) or valid.dtype != bool or episode.shape != (n,):
        raise ValueError("expected boolean valid[N,H] and episode[N]")
    if not 1 <= prefix <= h or draws < 1:
        raise ValueError("invalid prefix length or bootstrap count")

    def score(length):
        mask = valid[:, :length]
        rows, steps = np.nonzero(mask)
        if not len(rows):
            raise ValueError("no valid targets in selected interval")
        ids, group = np.unique(episode[rows], return_inverse=True)
        counts = np.bincount(group)
        total = []
        for prediction in (a, b):
            diff = prediction[rows, steps] - truth[rows, steps]
            if not np.isfinite(diff).all():
                raise ValueError("nonfinite prediction or label at a valid step")
            total.extend((np.bincount(group, np.mean(diff[:, :6] ** 2, axis=1)),
                          np.bincount(group, abs(diff[:, 6]))))
        stats = np.column_stack([counts, *total])

        def reduce(s):
            vals = s[..., 1:] / s[..., :1]
            vals[..., ::2] = np.sqrt(vals[..., ::2])
            return vals

        point = reduce(stats.sum(axis=0))
        ci = [None, None]
        if len(ids) > 1:
            rng = np.random.default_rng(seed)
            samples = []
            for start in range(0, draws, 64):
                idx = rng.integers(len(ids), size=(min(64, draws - start), len(ids)))
                out = reduce(stats[idx].sum(axis=1))
                samples.append(out[:, 2:] - out[:, :2])
            ci = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0).T.tolist()
        result = dict(episodes=len(ids), valid_steps=len(rows), horizon=length)
        for i, name in enumerate(("arm_rmse_rad", "gripper_mae_raw")):
            result[name] = dict(a=float(point[i]), b=float(point[i+2]),
                                b_minus_a=float(point[i+2]-point[i]), ci95=ci[i])
        return result

    return dict(prefix=score(prefix), full=score(h))


def jumps(applied, plan_id):
    """Largest absolute arm target change per adjacent pair, in one rollout."""
    u, plan = np.asarray(applied, dtype=np.float64), np.asarray(plan_id)
    if u.ndim != 2 or u.shape[1] != 7 or plan.shape != (len(u),) or not np.isfinite(u).all():
        raise ValueError("expected finite applied[T,7] and plan_id[T]")
    delta = np.max(np.abs(np.diff(u[:, :6], axis=0)), axis=1)
    changed = plan[1:] != plan[:-1]

    def describe(x):
        if not len(x):
            return {"n": 0, "median_rad": None, "p95_rad": None}
        return dict(n=len(x), median_rad=float(np.median(x)), p95_rad=float(np.percentile(x, 95)))

    return dict(replan=describe(delta[changed]), within=describe(delta[~changed]))


def takeover_coverage(offsets, prefix=4):
    """Each row gives sampled frame offsets relative to a single expert takeover."""
    if prefix < 1:
        raise ValueError("prefix must be positive")
    hits = [any(0 <= t < prefix for t in row) for row in offsets]
    return dict(takeovers=len(hits), covered=sum(hits),
                missed_rows=[i for i, hit in enumerate(hits) if not hit])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=DATA / "sim_windows.npz")
    parser.add_argument("--a", default="before")
    parser.add_argument("--b", default="uniform_channels_after")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--phase")
    parser.add_argument("--prefix", type=int, default=4)
    parser.add_argument("--rollout", type=Path, action="append", help="single-run NPZ, repeatable")
    parser.add_argument("--coverage", type=Path, help="JSON list of offset lists")
    args = parser.parse_args()
    try:
        if args.coverage:
            result = takeover_coverage(json.loads(args.coverage.read_text(encoding="utf8")), args.prefix)
        elif args.rollout:
            result = {}
            for path in args.rollout:
                with np.load(path, allow_pickle=False) as d:
                    result[str(path)] = jumps(d["applied"], d["plan_id"])
        else:
            with np.load(args.windows, allow_pickle=False) as d:
                keep = d["split"] == args.split
                if args.phase:
                    keep &= d["phase"] == args.phase
                result = dict(a=args.a, b=args.b, split=args.split, phase=args.phase,
                              windows=int(keep.sum()))
                fields = ("truth", "valid", "episode", args.a, args.b)
                result.update(compare(*(d[k][keep] for k in fields), prefix=args.prefix))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
