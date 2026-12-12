"""Export timed Subvox utterances and score text predictions against a fixed test split."""

import argparse
import csv
from itertools import groupby
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unicodedata


def export(args):
    sessions = [("train", path.resolve()) for path in args.train]
    sessions += [("test", path.resolve()) for path in args.test]
    if len({path for _, path in sessions}) != len(sessions):
        raise ValueError("A session must appear at most once across train and test")

    rows = []
    for session_number, (split, session) in enumerate(sessions, 1):
        meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
        offset = float(meta["videoStartOffsetSeconds"])
        last_frame = float(meta["videoLastFrameSeconds"])
        movie = session / "video.mov"
        if (
            meta.get("videoFile") != movie.name
            or not movie.is_file()
            or meta.get("videoError")
            or not math.isfinite(offset)
            or not math.isfinite(last_frame)
        ):
            raise ValueError(f"Missing or incomplete camera recording: {session}")
        if not (session / "motion.csv").is_file():
            raise ValueError(f"Missing motion.csv: {session}")
        before = len(rows)
        with (session / "events.csv").open(encoding="utf-8", newline="") as events:
            for event_number, event in enumerate(csv.DictReader(events), 1):
                label = event["label"].strip()
                if event["kind"] != "train" or not label:
                    continue
                start, end = float(event["start"]), float(event["end"])
                if not offset <= start < end <= last_frame:
                    raise ValueError(f"Event {event_number} lies outside the camera recording: {session}")
                clip_id = f"s{session_number:03d}-e{event_number:04d}"
                rows.append(
                    {
                        "id": clip_id,
                        "split": split,
                        "session": str(session),
                        "label": label,
                        "start": start,
                        "end": end,
                        "video_start": start - offset,
                        "clip": f"{clip_id}.mp4",
                    }
                )
        if len(rows) == before:
            raise ValueError(f"No labelled Train events: {session}")

    train_labels = {row["label"] for row in rows if row["split"] == "train"}
    test_labels = {row["label"] for row in rows if row["split"] == "test"}
    if len(train_labels) < 2 or not test_labels <= train_labels:
        raise ValueError("Training needs at least two commands and must cover all test labels")

    args.output.mkdir(parents=True, exist_ok=False)
    if args.mouth_model:
        export_mouth_clips(args, rows)
    else:
        for row in rows:
            source = Path(row["session"]) / "video.mov"
            subprocess.run(
                [
                    args.ffmpeg, "-nostdin", "-v", "error", "-ss", f"{row['video_start']:.6f}",
                    "-i", str(source), "-t", f"{row['end'] - row['start']:.6f}", "-map", "0:v:0",
                    "-an", "-vf", "fps=25", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(args.output / row["clip"]),
                ],
                check=True,
            )
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} clips to {args.output}")


def export_mouth_clips(args, rows):
    from mouth_crop import FPS, crop_video, face_landmarker

    with TemporaryDirectory(dir=args.output) as temp:
        for session, events in groupby(rows, key=lambda row: row["session"]):
            movie = Path(temp) / "mouth.mp4"
            with face_landmarker(args.mouth_model) as detector:
                report = crop_video(Path(session) / "video.mov", movie, detector, args.ffmpeg)
            for row in events:
                origin = row["start"] - row["video_start"]
                first = math.ceil(row["video_start"] * FPS - 1e-8)
                stop = math.ceil((row["end"] - origin) * FPS - 1e-8)
                if not 0 <= first < stop <= len(report.statuses):
                    raise ValueError(f"{row['id']} does not overlap the expected mouth video frames")
                subprocess.run(
                    [
                        args.ffmpeg, "-nostdin", "-v", "error", "-i", str(movie), "-map", "0:v:0", "-an",
                        "-vf", f"trim=start_frame={first}:end_frame={stop},setpts=PTS-STARTPTS",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(args.output / row["clip"]),
                    ],
                    check=True,
                )
                row["clip_first_frame_session_time"] = round(origin + first / FPS, 6)
                row["video_format"] = "mouth_96x96_25fps"
                for status, count in report.counts(first, stop).items():
                    row[f"mouth_{status}_frames"] = count
            movie.unlink()
    affected = sum(row["mouth_missing_frames"] > 0 for row in rows)
    if affected:
        print(f"{affected} clips contain blank mouth frames. See mouth_missing_frames in manifest.csv.")


def normalize(text):
    return "".join(
        character for character in unicodedata.normalize("NFKC", text).casefold()
        if not character.isspace() and not unicodedata.category(character).startswith("P")
    )


def distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        next_row = [index]
        for column, actual in enumerate(hypothesis, 1):
            next_row.append(min(row[column] + 1, next_row[-1] + 1, row[column - 1] + (expected != actual)))
        row = next_row
    return row[-1]


def score(args):
    with args.manifest.open(encoding="utf-8", newline="") as file:
        references = {
            row["id"]: normalize(row["label"])
            for row in csv.DictReader(file)
            if row["split"] == "test"
        }
    if not references or not all(references.values()):
        raise ValueError("Manifest needs test clips with nonempty reference labels")

    predictions = {}
    with args.predictions.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            clip_id = row["id"]
            if clip_id not in references or clip_id in predictions:
                raise ValueError(f"Unknown or duplicate test prediction: {clip_id}")
            predictions[clip_id] = normalize(row["prediction"])

    accepted = sum(bool(value) for value in predictions.values())
    hits = sum(predictions.get(clip_id, "") == label for clip_id, label in references.items())
    errors = sum(distance(label, predictions.get(clip_id, "")) for clip_id, label in references.items())
    print(json.dumps({
        "clips": len(references),
        "predictions_received": len(predictions),
        "exact_matches": hits,
        "accuracy": hits / len(references),
        "coverage": accepted / len(references),
        "accuracy_when_accepted": hits / accepted if accepted else None,
        "cer": errors / sum(map(len, references.values())),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("--train", type=Path, nargs="+", required=True)
    exporter.add_argument("--test", type=Path, nargs="+", required=True)
    exporter.add_argument("--output", type=Path, required=True)
    exporter.add_argument("--ffmpeg", default="ffmpeg")
    exporter.add_argument("--mouth-model", type=Path, help="MediaPipe .task file for aligned mouth crops")
    scorer = commands.add_parser("score")
    scorer.add_argument("manifest", type=Path)
    scorer.add_argument("predictions", type=Path, help="CSV with id,prediction columns")
    args = parser.parse_args()
    try:
        if args.command == "export":
            export(args)
        else:
            score(args)
    except (ImportError, OSError, KeyError, RuntimeError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
