"""Export compact evidence from two completed online evaluation directories."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

MODES = ["no_retrieval", "standard_rag", "active_rag"]
LABELS = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def export(dev, timing):
    rows, times = [read(p / "progress_predictions.jsonl") for p in (dev, timing)]
    assert len(rows) == 900 and len(times) == 270
    groups = defaultdict(dict)
    for row in rows:
        assert row["condition"] not in groups[row["id"]]
        groups[row["id"]][row["condition"]] = row
    assert len(groups) == 300 and all(set(group) == set(MODES) for group in groups.values())
    paired, examples, counts = [], {}, defaultdict(int)
    for _, g in sorted(groups.items()):
        b, r, a = [g[m] for m in MODES]
        paired.append("".join(str(LABELS.index(x)) for x in [
            b["gold"], b["prediction"], r["prediction"], a["prediction"]
        ]) + str(int(a["retrieved"])))
        base_ok, rag_ok = b["prediction"] == b["gold"], r["prediction"] == b["gold"]
        category = None
        if not base_ok and rag_ok:
            category = "rescued" if a["retrieved"] else "missed_help"
        elif base_ok and not rag_ok:
            category = "hurt" if a["retrieved"] else "averted_harm"
        if category:
            counts[category] += 1
            if category not in examples:
                examples[category] = dict(claim=b["claim"], gold=b["gold"],
                    predictions=[g[m]["prediction"] for m in MODES], confidence=b["confidence"])
    metrics = json.loads((dev / "summary.json").read_text())
    timings = {}
    common_ids = None
    for mode in MODES:
        items = [r for r in rows if r["condition"] == mode]
        metrics[mode]["retrieval_count"] = sum(r["retrieved"] for r in items)
        metrics[mode]["mean_passes"] = sum(r["model_passes"] for r in items) / 300
        metrics[mode]["evidence_claim_count"] = sum(r["gold"] != LABELS[2] for r in items)
        recalled = [r["evidence_recall_at_3"] for r in items if r["evidence_recall_at_3"] is not None]
        metrics[mode]["recall3_end_to_end"] = sum(recalled) / metrics[mode]["evidence_claim_count"]
        repeats = []
        for i in range(3):
            block = [r for r in times[i*90:(i+1)*90] if r["condition"] == mode]
            ids = {r["id"] for r in block}
            assert len(block) == len(ids) == 30
            if common_ids is None:
                common_ids = ids
            assert ids == common_ids
            repeats.append(sum(r["online_seconds"] for r in block) / 30)
        timings[mode] = repeats
    return dict(summary=metrics, paired="".join(paired), examples=examples, case_counts=dict(counts),
                timings=timings, gpu=json.loads((dev / "config.json").read_text())["gpu"],
                timing_gpu=json.loads((timing / "config.json").read_text())["gpu"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.dev, args.timing), indent=2))
