"""Run a CNVSRC or ViSpeR visual checkpoint on cropped, 25 fps mouth videos."""

import argparse
import csv
from io import BytesIO
from itertools import groupby
from pathlib import Path
import sys
from time import perf_counter
import zipfile

from chinese_lips import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Upstream CNVSRC VSR source directory")
    parser.add_argument("--family", choices=("cnvsrc", "visper"), default="cnvsrc")
    parser.add_argument("--config", type=Path, default=Path("conf/test_cnvsrc-multi.yaml"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="ZIP containing video paths from the manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--beam-size", type=int, default=0, help="0 for greedy CTC; official joint decoder uses 40")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import av
    import numpy as np
    from omegaconf import OmegaConf
    import torch

    sys.path.insert(0, str(args.repo.resolve()))
    from datamodule.transforms import TextTransform, VideoTransform
    torch.set_num_threads(args.threads)
    if args.family == "visper":
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

        if args.beam_size:
            parser.error("Use the ViSpeR upstream decoder for language-conditioned beam search")
        visper_config = args.repo / "conf/model"
        config = OmegaConf.create({
            "model": {"visual_backbone": OmegaConf.load(visper_config / "visual_backbone/resnet_conformer.yaml")}
        })
        assets = OmegaConf.load(visper_config / "default.yaml")
        text = TextTransform(
            sp_model_path=str(args.repo / assets.spm_model), dict_path=str(args.repo / assets.spm_dict)
        )
    else:
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E

        config = OmegaConf.load(args.repo / args.config)
        text = TextTransform()
    video = VideoTransform("test")
    units = text.token_list
    model = E2E(len(units), config.model.visual_backbone)
    with args.weights.open("rb") as file:
        weights = torch.load(file, map_location="cpu", weights_only=True)
    if args.family == "visper" and "state_dict" in weights:
        weights = {
            name.removeprefix("model."): value for name, value in weights["state_dict"].items()
            if name.startswith("model.")
        }
    model.load_state_dict(weights)
    del weights
    model = model.eval().to(args.device)

    search = None
    if args.beam_size:
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.scorers.length_bonus import LengthBonus

        search = BatchBeamSearch(
            beam_size=args.beam_size,
            vocab_size=len(units),
            weights={"decoder": 0.7, "ctc": 0.3, "length_bonus": 0.0},
            scorers={**model.scorers(), "length_bonus": LengthBonus(len(units))},
            sos=model.sos, eos=model.eos, token_list=units, pre_beam_score_key="decoder",
        ).eval().to(args.device)

    fields = ["id", "prediction", "duration_seconds", "inference_seconds"]
    ignored = {0, model.eos}
    if args.family == "visper":
        ignored.update(units.index(f"<{language}>") for language in ("en", "ar", "es", "fr", "zh"))
    previous = {}
    if args.resume and args.output.exists():
        previous = {row["id"]: row for row in read_csv(args.output)}
    archive = zipfile.ZipFile(args.archive) if args.archive else None
    try:
        rows = [row for row in read_csv(args.manifest) if row["split"] == "test"]
        mode = "a" if previous else "x"
        with args.output.open(mode, encoding="utf-8", newline="") as file, torch.inference_mode():
            predictions = csv.DictWriter(file, fieldnames=fields)
            if not previous:
                predictions.writeheader()
            for number, row in enumerate(rows, 1):
                if row["id"] in previous:
                    continue
                source = BytesIO(archive.read(row["clip"])) if archive else str(args.manifest.parent / row["clip"])
                with av.open(source) as container:
                    stream = container.streams.video[0]
                    if stream.average_rate != 25:
                        raise ValueError(f"{row['id']}: expected 25 fps, got {stream.average_rate}")
                    frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])
                if frames.shape[1:3] != (96, 96):
                    raise ValueError(f"{row['id']}: expected a 96×96 aligned mouth crop")
                pixels = video(torch.from_numpy(frames).permute(0, 3, 1, 2)).unsqueeze(0).to(args.device)
                start = perf_counter()
                features, _ = model.encoder(pixels, None)
                if search is None:
                    path = model.ctc.argmax(features).flatten().tolist()
                    tokens = [token for token, _ in groupby(path) if token not in ignored]
                else:
                    hypotheses = search(features.squeeze(0))
                    tokens = hypotheses[0].yseq.tolist()[1:-1] if hypotheses else []
                elapsed = perf_counter() - start
                predictions.writerow({
                    "id": row["id"], "prediction": text.post_process(torch.tensor(tokens, dtype=torch.long)),
                    "duration_seconds": len(frames) / 25, "inference_seconds": elapsed,
                })
                file.flush()
                if number == 1 or number % 10 == 0:
                    print(f"{number}/{len(rows)} {row['id']} {elapsed:.3f}s", flush=True)
    finally:
        if archive is not None:
            archive.close()


if __name__ == "__main__":
    main()
