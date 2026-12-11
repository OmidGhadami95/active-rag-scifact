"""Validate compact recorded results and reproduce the report statistics on CPU."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

LABELS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
MODES = ("no_retrieval", "standard_rag", "active_rag")


def score(y, p):
    matrix = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    diag = np.diag(matrix)
    denom = matrix.sum(0) + matrix.sum(1)
    f = np.divide(2 * diag, denom, out=np.zeros(3), where=denom != 0)
    return float(f.mean()), f, float(diag.sum() / len(y)), matrix


def analyze(data):
    paired = np.array(list(data["paired"]), dtype=int).reshape(-1, 5)
    assert len(paired) == 300
    y, b, r, a, gate = paired.T
    assert np.isin(paired[:, :4], range(3)).all() and np.isin(gate, [0, 1]).all()
    gate = gate.astype(bool)
    pred = dict(zip(MODES, (b, r, a)))
    summary = data["summary"]
    assert int(gate.sum()) == summary["active_rag"]["retrieval_count"]
    for mode in MODES:
        f1, fs, acc, matrix = score(y, pred[mode])
        got = summary[mode]
        assert np.isclose(f1, got["macro_f1"]) and np.isclose(acc, got["accuracy"])
        assert np.allclose(fs, [got["per_class_f1"][label] for label in LABELS])
        assert int((y != 2).sum()) == got["evidence_claim_count"]
        got["recall3_given_retrieval"] = got["document_recall_at_3"]
        got["confusion"] = matrix.tolist()
    mismatch = int(np.count_nonzero(np.where(gate, r, b) != a))
    cases = {
        "rescued": (~(b == y) & (r == y) & gate),
        "missed_help": (~(b == y) & (r == y) & ~gate),
        "hurt": ((b == y) & ~(r == y) & gate),
        "averted_harm": ((b == y) & ~(r == y) & ~gate),
    }
    counts = {k: int(v.sum()) for k, v in cases.items() if v.any()}
    assert counts == data["case_counts"]
    draws = {k: [] for k in MODES[:2]}
    groups = [np.flatnonzero(y == n) for n in range(3)]
    rng = np.random.default_rng(142)
    for _ in range(2000):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        active_f1 = score(y[idx], a[idx])[0]
        for other in draws:
            draws[other].append(active_f1 - score(y[idx], pred[other][idx])[0])
    boot = {"active_rag_minus_" + k: {
        "delta": summary["active_rag"]["macro_f1"] - summary[k]["macro_f1"],
        "ci95": np.quantile(v, [0.025, 0.975]).tolist()
    } for k, v in draws.items()}
    rng = np.random.default_rng(242)
    random_f1 = []
    for _ in range(1000):
        idx = rng.choice(len(y), int(gate.sum()), replace=False)
        p = b.copy()
        p[idx] = r[idx]
        random_f1.append(score(y, p)[0])
    random_control = dict(retrieval_count=int(gate.sum()), mean=float(np.mean(random_f1)),
        central95=np.quantile(random_f1, [0.025, 0.975]).tolist(),
        fraction_at_least_active=float(np.mean(np.array(random_f1) >= summary["active_rag"]["macro_f1"])))
    timings = {}
    for mode, means in data["timings"].items():
        assert len(means) == 3 and all(value > 0 for value in means)
        timings[mode] = dict(n=90, repeat_means=means, mean_seconds=float(np.mean(means)))
    examples = {}
    for key, value in data["examples"].items():
        examples[key] = dict(claim=value["claim"], gold=value["gold"], confidence=value["confidence"])
        examples[key].update({mode: {"prediction": p} for mode, p in zip(MODES, value["predictions"])})
    return dict(n=300, gold_counts=dict(zip(LABELS, map(int, np.bincount(y, minlength=3)))),
        summary=summary, paired_bootstrap=boot, random_control=random_control,
        timing=timings, case_counts=counts, examples=examples,
        active_replay_mismatch_count=mismatch,
        config={"gpu": "four " + data["gpu"] + " GPUs", "transformers": "4.44.2"},
        timing_config={"gpu": "four " + data["timing_gpu"] + " GPUs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(json.loads(args.input.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("gold_counts", "paired_bootstrap", "random_control", "active_replay_mismatch_count", "timing")}, indent=2))
