"""Align faces and render a 96×96, 25 fps mouth video with no audio track."""

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


FPS = 25
SIZE = 96
EYES = (33, 133, 362, 263)
OUTER_LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
              375, 321, 405, 314, 17, 84, 181, 91, 146)


@dataclass
class CropReport:
    statuses: list[str]

    def counts(self, start=0, end=None):
        section = self.statuses[start:end]
        return {key: section.count(key) for key in ("detected", "interpolated", "missing")}


def estimate_pose(eyes):
    import numpy as np

    # The target interocular scale is close to the 74-pixel reference used by CNVSRC.
    source = np.asarray(eyes)
    if not np.isfinite(source).all() or np.linalg.norm(source[3] - source[0]) < 6:
        return None
    target_x = np.array([-37.0, -16.0, 16.0, 37.0])
    center = source.mean(axis=0)
    centered = source - center
    total = (centered * centered).sum()
    a, b = target_x @ centered / total
    linear = np.array([[a, b], [-b, a]])
    return np.column_stack((linear, -linear @ center))


def repaired_frames(frames, max_gap):
    """Fill short detection gaps without changing the ordered video frame count."""
    pending = []
    previous = None
    long_gap = False
    for image, transform in frames:
        if transform is None:
            if long_gap:
                yield image, None, "missing"
                continue
            pending.append(image)
            if len(pending) > max_gap:
                for missing in pending:
                    yield missing, None, "missing"
                pending.clear()
                previous = None
                long_gap = True
            continue
        for position, missing in enumerate(pending, 1):
            weight = position / (len(pending) + 1)
            filled = transform if previous is None else previous + (transform - previous) * weight
            yield missing, filled, "interpolated"
        pending.clear()
        yield image, transform, "detected"
        previous = transform
        long_gap = False
    for missing in pending:
        yield missing, previous, "interpolated" if previous is not None else "missing"


def decoded_frames(pipe):
    import numpy as np

    while magic := pipe.readline():
        if magic.strip() != b"P6":
            raise ValueError("Unexpected FFmpeg RGB frame header")
        width, height = map(int, pipe.readline().split())
        if pipe.readline().strip() != b"255":
            raise ValueError("Expected 8-bit FFmpeg RGB frames")
        pixels = pipe.read(width * height * 3)
        if len(pixels) != width * height * 3:
            raise ValueError("Incomplete FFmpeg RGB frame")
        yield np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)


def tracked_frames(pipe, detector, max_gap):
    import mediapipe as mp
    import numpy as np

    centers = deque(maxlen=3)
    missing = 0
    for index, rgb in enumerate(decoded_frames(pipe)):
        height, width = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(image, index * 1000 // FPS)
        if result.face_landmarks:
            points = np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]])
            lips = points[list(OUTER_LIPS)]
            transform = estimate_pose(points[list(EYES)])
            if transform is not None and np.isfinite(lips).all():
                missing = 0
                centers.append(transform[:, :2] @ lips.mean(axis=0) + transform[:, 2])
                transform[:, 2] += SIZE / 2 - np.mean(centers, axis=0)
                yield rgb, transform
                continue
        missing += 1
        if missing > max_gap:
            centers.clear()
        yield rgb, None


def crop_video(source, output, detector, ffmpeg, max_gap=5):
    import cv2
    import numpy as np

    decode = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-map", "0:v:0",
        "-an", "-vf", f"fps={FPS}:start_time=0", "-c:v", "ppm", "-f", "image2pipe", "-",
    ]
    encode = [
        ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{SIZE}x{SIZE}", "-framerate", str(FPS), "-i", "-", "-an",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
    ]
    statuses = []
    blank = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    with TemporaryDirectory(dir=output.parent) as temp:
        temporary = Path(temp) / "mouth.mp4"
        with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader:
            with subprocess.Popen([*encode, str(temporary)], stdin=subprocess.PIPE) as writer:
                try:
                    tracked = tracked_frames(reader.stdout, detector, max_gap)
                    for rgb, transform, status in repaired_frames(tracked, max_gap):
                        patch = blank if transform is None else cv2.warpAffine(rgb, transform, (SIZE, SIZE))
                        writer.stdin.write(patch.tobytes())
                        statuses.append(status)
                except BaseException:
                    reader.terminate()
                    writer.terminate()
                    raise
                writer.stdin.close()
                if writer.wait():
                    raise ValueError(f"FFmpeg could not encode the mouth video: {source}")
            if reader.wait():
                raise ValueError(f"FFmpeg could not decode the source video: {source}")
        if "detected" not in statuses:
            raise ValueError(f"No usable face landmarks in {source}")
        temporary.replace(output)
    return CropReport(statuses)


def face_landmarker(model):
    import mediapipe as mp

    return mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        parser.error("Output must be a new .mp4 file")
    try:
        with face_landmarker(args.model) as detector:
            report = crop_video(args.source, args.output, detector, args.ffmpeg)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"output": str(args.output), **report.counts()}))


if __name__ == "__main__":
    main()
