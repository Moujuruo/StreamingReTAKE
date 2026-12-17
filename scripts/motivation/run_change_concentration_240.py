"""Visual-change concentration across 240 unlabeled videos (Appendix A.5 / Table S1).

Computes z_t = L2-normalized mean projected visual token of frame t,
c_t = 1 - <z_t, z_{t-1}>, and per-video shares carried by the top-10%/20%/30% frames.
Only the vision encoder + merger is run (no LLM prefill).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from streamingretake.backends.qwen3vl import Qwen3VLBackend, Qwen3VLBackendConfig
from streamingretake.video import iter_video_frames


def candidates(root: Path, source: str) -> list[Path]:
    if source == "streamingbench":
        return sorted((root / "StreamingBench" / "videos").glob("**/video.mp4"))
    if source == "videomme":
        return sorted((root / "Video-MME" / "data").glob("*.mp4"))
    if source == "longvideobench":
        return sorted((root / "LongVideoBench" / "videos").glob("*.mp4"))
    if source == "ovo":
        return sorted((root / "OVO-Bench" / "chunked_videos").glob("*.mp4"))
    raise ValueError(source)


def pick(root: Path, source: str, n: int, seed: int) -> list[Path]:
    paths = candidates(root, source)
    key = lambda p: hashlib.sha256(f"{seed}\0{source}\0{p.relative_to(root)}".encode()).hexdigest()  # noqa: E731
    return sorted(paths, key=key)[:n]


def stats(protos: np.ndarray) -> dict:
    z = protos / np.linalg.norm(protos, axis=1, keepdims=True)
    c = np.clip(1.0 - (z[1:] * z[:-1]).sum(1), 0.0, None)
    out = {"frames": int(len(z))}
    total = float(c.sum())
    if total <= 0:
        return out
    ordered = np.sort(c)[::-1]
    for frac in (0.1, 0.2, 0.3):
        k = max(1, math.ceil(len(c) * frac))
        out[f"top{int(frac*100)}_share"] = float(ordered[:k].sum() / total)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--benchmark-root", required=True, help="Parent directory containing StreamingBench, Video-MME, LongVideoBench, and OVO-Bench")
    ap.add_argument("--sources", nargs="+", default=["streamingbench", "videomme", "longvideobench", "ovo"])
    ap.add_argument("--per-source", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--max-seconds", type=float, default=900.0)
    ap.add_argument("--max-pixels", type=int, default=357_376)
    ap.add_argument("--decode-max-pixels", type=int, default=552_960)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    root = Path(args.benchmark_root)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    picked = {s: pick(root, s, args.per_source, args.seed) for s in args.sources}
    jobs = [(s, picked[s][i]) for i in range(args.per_source) for s in args.sources if i < len(picked[s])]
    jobs = jobs[args.shard :: args.num_shards]
    backend = Qwen3VLBackend(Qwen3VLBackendConfig(model_path=args.model, device=args.device, max_pixels=args.max_pixels))
    rec_path = out / f"records_shard{args.shard}.jsonl"
    done = set()
    if rec_path.exists():
        done = {json.loads(l)["path"] for l in rec_path.read_text().splitlines() if l.strip()}
    with rec_path.open("a") as fh:
        for i, (source, path) in enumerate(jobs):
            if str(path) in done:
                continue
            t0 = time.time()
            try:
                info, it = iter_video_frames(path, args.fps, args.decode_max_pixels, end_time=args.max_seconds)
                protos = []
                for _, frame in it:
                    feats = backend.encode_prepared_frame(backend.prepare_frame(frame))
                    protos.append(feats.tokens.float().mean(0).cpu().numpy())
                if len(protos) < 3:
                    continue
                rec = {"source": source, "path": str(path), "duration": info.duration, **stats(np.stack(protos))}
            except Exception as exc:  # keep going; record failure
                rec = {"source": source, "path": str(path), "error": repr(exc)}
            rec["wall"] = time.time() - t0
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"[{i+1}/{len(jobs)}] {source} {path.name} {rec.get('frames')} {rec.get('top20_share')}", flush=True)


if __name__ == "__main__":
    main()
