from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from .backends.qwen3vl import Qwen3VLBackend, Qwen3VLBackendConfig
from .config import ResourceConfig
from .stream import StreamingCompressor
from .video import iter_video_frames, prefetch_map

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
BACKWARD = {"EPM", "ASI", "HLD"}
REALTIME = {"STU", "OJR", "ATR", "ACR", "OCR", "FPD"}
FORWARD = {"REC", "SSR", "CRR"}
ALL_TASKS = sorted(BACKWARD | REALTIME | FORWARD)


def allowed_first_tokens(record: dict[str, Any]) -> tuple[str, ...]:
    task = str(record["task"])
    if task in BACKWARD | REALTIME:
        return tuple(chr(65 + index) for index in range(len(record["options"])))
    if task in {"SSR", "CRR"}:
        return ("Yes", "No")
    if task == "REC":
        return ()
    raise ValueError(f"unsupported OVO task: {task}")


def build_prompt(record: dict[str, Any], test_index: int | None = None) -> str:
    task = record["task"]
    if task in BACKWARD | REALTIME:
        options = "; ".join(f"{chr(65 + index)}. {option}" for index, option in enumerate(record["options"])) + ";"
        return (
            f"\nQuestion: {record['question']}\nOptions:\n{options}\n\n"
            "Respond only with the letter corresponding to your chosen option (e.g., A, B, C).\n"
            "Do not include any additional text or explanation in your response.\n"
        )
    if test_index is None:
        raise ValueError(f"{task} requires a test_info index")
    if task == "REC":
        question = f"How many times did they {record['activity']}?"
        return (
            "You're watching a video in which people may perform a certain type of action repetitively.\n"
            "The people performing this kind of action are referred to as 'they' below. Count complete motions across "
            "all people.\n"
            f"{question}\nProvide only a single number (for example, 0, 1, 2, or 3)."
        )
    if task == "SSR":
        step = record["test_info"][test_index]["step"]
        return (
            "You're watching a tutorial video containing a sequence of steps.\n"
            f"Target step: {step}\nDetermine whether the person is currently performing this step.\n"
            "Answer only with Yes or No."
        )
    if task == "CRR":
        return (
            "Decide whether the visual content available so far, especially the latest frames, provides enough "
            f"information to answer this question:\n{record['question']}\nAnswer only with Yes or No."
        )
    raise ValueError(f"unsupported OVO task: {task}")


def _activation_time(record: dict[str, Any], duration: float, fps: float) -> float:
    task = record["task"]
    if task in BACKWARD | REALTIME:
        return max(0.0, duration - 1.0 / fps)
    if task == "CRR":
        return float(record["ask_time"])
    return 0.0


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


class OVORunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.backend = Qwen3VLBackend(
            Qwen3VLBackendConfig(
                model_path=args.model,
                device=args.device,
                dtype=args.dtype,
                max_pixels=args.max_pixels,
                scorer_aware_early_stop=True,
                reduce_probe_attention=True,
            )
        )
        self.resources = ResourceConfig(
            average_visual_tokens=args.average_visual_tokens,
            average_kv_tokens=args.average_kv_tokens,
            kv_capacity=args.kv_capacity,
            recent_window=args.recent_window,
            fps=args.fps,
        )
        if "8b" in args.model.lower():
            hld_handler = partial(
                self._hld,
                recent_window=args.recent_window,
                max_pixels=args.max_pixels,
                kv_capacity=args.kv_capacity,
            )
        else:
            hld_handler = self._hld
        self._handlers = {
            **{task: ("realtime", self._normal) for task in REALTIME},
            **{task: ("backward", self._normal) for task in BACKWARD},
            **{task: ("forward", self._forward) for task in FORWARD},
            "HLD": ("backward", hld_handler),
        }
        self.results: dict[str, list[dict[str, Any]]] = {"backward": [], "realtime": [], "forward": []}
        output = Path(args.output)
        if args.resume and output.exists():
            loaded = json.loads(output.read_text(encoding="utf-8"))
            for group in self.results:
                self.results[group] = list(loaded.get(group, []))

    def _stream(
        self,
        video: Path,
        prompt: str,
        record: dict[str, Any],
        first_tokens: tuple[str, ...] | None = None,
        *,
        resources: ResourceConfig | None = None,
    ) -> tuple[str, dict[str, Any]]:
        compressor = StreamingCompressor(self.backend, resources or self.resources)
        info, frames = iter_video_frames(video, self.args.fps, self.args.decode_max_pixels)
        activation = _activation_time(record, info.duration, self.args.fps)
        started = time.perf_counter()
        if self.args.prefetch_frames:

            def prepare_single(item: tuple[float, object]) -> tuple[float, Any]:
                timestamp, image = item
                return timestamp, self.backend.prepare_frame(image)

            for timestamp, prepared in prefetch_map(frames, prepare_single, self.args.prefetch_frames):
                active_query = prompt if timestamp + 1e-6 >= activation else None
                features = self.backend.encode_prepared_frame(prepared)
                compressor.process_features(features, timestamp=timestamp, active_query=active_query)
        else:
            for timestamp, image in frames:
                active_query = prompt if timestamp + 1e-6 >= activation else None
                compressor.process_frame(image, timestamp=timestamp, active_query=active_query)

        if compressor.frame_index == 0:
            raise RuntimeError(f"video decoder produced no frames for {video}")
        response = compressor.answer(
            prompt,
            max_new_tokens=self.args.max_new_tokens,
            allowed_first_tokens=first_tokens,
        )
        telemetry: dict[str, Any] = compressor.telemetry()
        telemetry.update(
            {
                "video_duration": info.duration,
                "wall_seconds": time.perf_counter() - started,
                "query_activation": activation,
                "fps": self.args.fps,
            }
        )
        return response, telemetry

    def _normal(
        self,
        record: dict[str, Any],
        *,
        resources: ResourceConfig | None = None,
    ) -> dict[str, Any]:
        prompt = build_prompt(record)
        video = Path(self.args.chunked_dir) / f"{record['id']}.mp4"
        response, telemetry = self._stream(
            video,
            prompt,
            record,
            allowed_first_tokens(record) if self.args.invalid_output_fallback else None,
            resources=resources,
        )
        return {
            "id": record["id"],
            "video": record["video"],
            "task": record["task"],
            "question": record["question"],
            "response": response,
            "ground_truth": chr(65 + int(record["gt"])),
            "streamingretake": telemetry,
        }

    def _hld(
        self,
        record: dict[str, Any],
        *,
        recent_window: int = 16,
        max_pixels: int = 262144,
        kv_capacity: int = 2048,
    ) -> dict[str, Any]:
        resources = replace(self.resources, recent_window=recent_window, kv_capacity=kv_capacity)
        prev_config = self.backend.config
        self.backend.config = replace(prev_config, max_pixels=max_pixels)
        try:
            return self._normal(record, resources=resources)
        finally:
            self.backend.config = prev_config

    def _forward(self, record: dict[str, Any]) -> dict[str, Any]:
        result = copy.deepcopy(record)
        selected_tests = []
        for index, test in enumerate(result["test_info"]):
            prompt = build_prompt(record, index)
            video = Path(self.args.chunked_dir) / f"{record['id']}_{index}.mp4"
            response, telemetry = self._stream(
                video,
                prompt,
                record,
                allowed_first_tokens(record) if self.args.invalid_output_fallback else None,
            )
            test["response"] = response
            test["streamingretake"] = telemetry
            selected_tests.append(test)
        result["test_info"] = selected_tests
        return result

    def run(self) -> dict[str, list[dict[str, Any]]]:
        annotations = json.loads(Path(self.args.annotations).read_text(encoding="utf-8"))
        tasks = set(self.args.tasks)
        requested_ids = set(self.args.ids or [])
        selected = [
            record
            for index, record in enumerate(annotations)
            if record["task"] in tasks
            and (not requested_ids or int(record["id"]) in requested_ids)
            and index % self.args.num_shards == self.args.shard_id
        ]
        if self.args.limit:
            selected = selected[: self.args.limit]
        completed = {int(record["id"]) for group in self.results.values() for record in group if "id" in record}
        pending = [record for record in selected if int(record["id"]) not in completed]
        for position, record in enumerate(pending, start=1):
            print(f"[{position}/{len(pending)}] id={record['id']} task={record['task']}", flush=True)
            group, handler = self._handlers[record["task"]]
            self.results[group].append(handler(record))
            _write_json(Path(self.args.output), self.results)
        _write_json(Path(self.args.output), self.results)
        return self.results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate StreamingReTAKE (Qwen3-VL-8B) on OVO-Bench")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace model name or local path")
    parser.add_argument("--ovo-root", required=True, help="Path to OVO-Bench dataset root")
    parser.add_argument("--annotations", help="Override path to ovo_bench_new.json")
    parser.add_argument("--chunked-dir", help="Override path to chunked_videos directory")
    parser.add_argument("--output", default="outputs/ovo/streamingretake.json")
    parser.add_argument("--resume", action="store_true", help="Resume an existing shard output by annotation id")
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=sorted(REALTIME | BACKWARD))
    parser.add_argument("--ids", nargs="+", type=int, help="Optional annotation IDs for smoke testing")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--average-visual-tokens", type=int, default=72, help="Per-frame visual budget B")
    parser.add_argument("--average-kv-tokens", type=float, default=24.0, help="Long-term retention rate K")
    parser.add_argument("--recent-window", type=int, default=32, help="Recent window size W")
    parser.add_argument("--kv-capacity", type=int, default=4096, help="Long-term / answer KV capacity M_KV")
    parser.add_argument("--max-pixels", type=int, default=357376)
    parser.add_argument("--decode-max-pixels", type=int, default=552960)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prefetch-frames", type=int, default=8)
    parser.add_argument(
        "--invalid-output-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fallback to highest-logit valid option letter if greedy output is unparseable",
    )
    args = parser.parse_args(argv)
    root = Path(args.ovo_root)
    args.annotations = args.annotations or str(root / "data" / "ovo_bench_new.json")
    args.chunked_dir = args.chunked_dir or str(root / "chunked_videos")
    if not 0 <= args.shard_id < args.num_shards:
        parser.error("require 0 <= shard-id < num-shards")
    if args.prefetch_frames < 0:
        parser.error("prefetch-frames must be non-negative")
    return args


def main(argv: list[str] | None = None) -> None:
    OVORunner(parse_args(argv)).run()


if __name__ == "__main__":
    main()
