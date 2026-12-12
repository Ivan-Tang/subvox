"""Build a frozen Chinese-LiPS test manifest and compare visual-only predictions."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics
import zipfile

from video_baseline import distance, normalize


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def manifest(args):
    with zipfile.ZipFile(args.archive) as archive:
        videos = {}
        for name in archive.namelist():
            path = Path(name)
            if path.suffix != ".mp4":
                continue
            clip_id = path.stem.removesuffix("_FACE")
            if clip_id in videos:
                raise ValueError(f"Duplicate video ID: {clip_id}")
            videos[clip_id] = name
    speakers = defaultdict(list)
    ids = set()
    for row in read_csv(args.metadata):
        clip_id = row["ID"]
        speaker = clip_id.split("_", 1)[0]
        if clip_id in ids or not normalize(row["TEXT"]):
            raise ValueError(f"Duplicate ID or empty transcript: {clip_id}")
        ids.add(clip_id)
        speakers[speaker].append({
            "id": clip_id, "speaker": speaker, "split": "test", "topic": row["TOPIC"],
            "label": row["TEXT"], "clip": videos[clip_id],
        })
    rows = []
    for speaker in sorted(speakers):
        clips = sorted(speakers[speaker], key=lambda row: sha256(
            f"{args.seed}:{row['id']}".encode()
        ).digest())
        rows.extend(clips[:args.per_speaker])
    write_csv(args.output, rows)
    print(f"{len(rows)} clips across {len(speakers)} speakers ({len(ids)} official test references)")


def metrics(rows):
    characters = sum(row["characters"] for row in rows)
    seconds = sum(row["video_seconds"] for row in rows)
    infer = [row["inference_seconds"] for row in rows if row["inference_seconds"] is not None]
    exact = sum(row["edits"] == 0 for row in rows)
    accepted = sum(row["nonempty"] for row in rows)
    result = {
        "clips": len(rows),
        "reference_characters": characters,
        "cer": sum(row["edits"] for row in rows) / characters,
        "exact_match": exact / len(rows),
        "coverage": accepted / len(rows),
        "exact_match_when_nonempty": exact / accepted if accepted else None,
    }
    if len(infer) == len(rows) and seconds > 0:
        result["inference_rtf"] = sum(infer) / seconds
        result["median_inference_seconds"] = statistics.median(infer)
    return result


def paired_ci(groups, baseline, variant, repeats, seed):
    randomizer = random.Random(seed)
    speakers = sorted(groups[baseline])
    counts = {
        speaker: (sum(item["edits"] for item in groups[baseline][speaker]),
                  sum(item["edits"] for item in groups[variant][speaker]),
                  sum(item["characters"] for item in groups[baseline][speaker]))
        for speaker in speakers
    }
    samples = []
    for _ in range(repeats):
        draws = Counter(randomizer.choices(speakers, k=len(speakers)))
        numerator = sum((counts[s][1] - counts[s][0]) * n for s, n in draws.items())
        denominator = sum(counts[s][2] * n for s, n in draws.items())
        samples.append(numerator / denominator)
    samples.sort()
    return [samples[int(0.025 * (repeats - 1))], samples[int(0.975 * (repeats - 1))]]


def score(args):
    refs = {row["id"]: row for row in read_csv(args.manifest) if row["split"] == "test"}
    if not refs:
        raise ValueError("No test references")
    by_cluster = {}
    result = {}
    for path in args.predictions:
        if path.stem in result:
            raise ValueError(f"Duplicate model name: {path.stem}")
        predictions = {}
        for row in read_csv(path):
            clip_id = row["id"]
            if clip_id in predictions or clip_id not in refs:
                raise ValueError(f"Duplicate or unknown prediction ID: {clip_id}")
            predictions[clip_id] = row
        if not args.allow_missing and predictions.keys() != refs.keys():
            raise ValueError(f"{path} has {len(predictions)} predictions for {len(refs)} test clips")
        groups = defaultdict(list)
        for clip_id, ref_row in refs.items():
            ref = normalize(ref_row["label"])
            if not ref:
                raise ValueError(f"Empty reference: {clip_id}")
            pred_row = predictions.get(clip_id, {})
            pred = normalize(pred_row.get("prediction", "").replace("<unk>", "\ufffd"))
            groups[ref_row[args.cluster_column]].append({
                "edits": distance(ref, pred),
                "characters": len(ref),
                "nonempty": bool(pred),
                "video_seconds": float(pred_row.get("duration_seconds") or 0),
                "inference_seconds": float(pred_row["inference_seconds"])
                if pred_row.get("inference_seconds") else None,
            })
        rows = [row for group in groups.values() for row in group]
        by_cluster[path.stem] = groups
        result[path.stem] = metrics(rows)
        result[path.stem]["cluster_macro_cer"] = statistics.mean(metrics(group)["cer"] for group in groups.values())
        result[path.stem]["predictions_received"] = len(predictions)
        result[path.stem]["by_reference_length"] = {
            name: metrics(bucket) for name, bucket in {
                "1-10": [row for row in rows if row["characters"] <= 10],
                "11-20": [row for row in rows if 10 < row["characters"] <= 20],
                "21+": [row for row in rows if row["characters"] > 20],
            }.items() if bucket
        }
    baseline = next(iter(result))
    comparisons = {
        name: {
            "cer_difference": values["cer"] - result[baseline]["cer"],
            "cluster_bootstrap_95_ci": paired_ci(by_cluster, baseline, name, 2000, 20251211)
            if len(by_cluster[baseline]) > 1 else None,
        }
        for name, values in result.items() if name != baseline
    }
    output = {
        "cluster_column": args.cluster_column, "clusters": len(by_cluster[baseline]),
        "models": result, "relative_to": baseline, "paired": comparisons,
    }
    payload = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("manifest")
    sample.add_argument("metadata", type=Path)
    sample.add_argument("archive", type=Path)
    sample.add_argument("output", type=Path)
    sample.add_argument("--per-speaker", type=int, help="Seeded cap per test speaker; omit for full test")
    sample.add_argument("--seed", type=int, default=20251211)
    compare = commands.add_parser("score")
    compare.add_argument("manifest", type=Path)
    compare.add_argument("predictions", nargs="+", type=Path)
    compare.add_argument("--output", type=Path)
    compare.add_argument("--cluster-column", default="speaker", help="Use session for self-recorded clips")
    compare.add_argument("--allow-missing", action="store_true", help="Count missing test predictions as empty")
    args = parser.parse_args()
    if args.command == "manifest":
        if args.per_speaker is not None and args.per_speaker < 1:
            parser.error("--per-speaker must be at least 1")
        manifest(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
