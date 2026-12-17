from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .backends.qwen3vl import Qwen3VLBackend, Qwen3VLBackendConfig
from .config import ResourceConfig
from .pacing import PACED_INPUT_CONTRACT, PacedInputTracker, PacedPreparedArrival
from .stream import StreamingCompressor
from .streamingbench import (
    DEFAULT_MODEL,
    DEFAULT_STREAMINGBENCH,
    DEFAULT_TRACKS,
    LOCAL_CSV_VARIANT,
    REALTIME_MANIFEST_VARIANT,
    TRACK_SPECS,
    StreamingBenchQuestion,
    _atomic_write_json,
    build_prompt,
    extract_prediction,
    file_sha256,
    group_questions,
    load_evaluation_questions,
    validate_questions,
)
from .video import VideoInfo, iter_video_frames, prefetch_map

SHARD_STRATEGIES = ("balanced_context", "video_modulo")
DEFAULT_SHARD_STRATEGY = "balanced_context"


def assign_question_groups(
    questions: list[StreamingBenchQuestion],
    requested_ids: set[str],
    *,
    num_shards: int,
    strategy: str = DEFAULT_SHARD_STRATEGY,
) -> tuple[list[tuple[StreamingBenchQuestion, list[StreamingBenchQuestion]]], ...]:
    """Assign complete videos deterministically to shards before resume filtering."""

    if strategy not in SHARD_STRATEGIES:
        raise ValueError(f"unsupported StreamingBench shard strategy: {strategy}")
    if num_shards < 1:
        raise ValueError("num_shards must be positive")

    groups: list[
        tuple[
            int,
            tuple[str, int],
            list[tuple[StreamingBenchQuestion, list[StreamingBenchQuestion]]],
        ]
    ] = []
    for group_index, (key, rows) in enumerate(group_questions(questions)):
        selected = [
            (question, rows[:index])
            for index, question in enumerate(rows)
            if not requested_ids or question.question_id in requested_ids
        ]
        if selected:
            groups.append((group_index, key, selected))

    assigned: list[
        list[tuple[int, tuple[str, int], list[tuple[StreamingBenchQuestion, list[StreamingBenchQuestion]]]]]
    ] = [[] for _ in range(num_shards)]
    if strategy == "video_modulo":
        for group in groups:
            assigned[group[0] % num_shards].append(group)
    else:
        loads = [0.0] * num_shards

        def weight(
            group: tuple[
                int,
                tuple[str, int],
                list[tuple[StreamingBenchQuestion, list[StreamingBenchQuestion]]],
            ],
        ) -> float:
            return max(question.timestamp_seconds for question, _prior in group[2])

        for group in sorted(groups, key=lambda item: (-weight(item), item[1][0], item[1][1])):
            shard_id = min(range(num_shards), key=lambda candidate: (loads[candidate], candidate))
            assigned[shard_id].append(group)
            loads[shard_id] += weight(group)
        for shard in assigned:
            shard.sort(key=lambda item: item[0])

    return tuple([question for _group_index, _key, rows in shard for question in rows] for shard in assigned)


class StreamingBenchRunner:
    """StreamingReTAKE evaluator on StreamingBench with causal prefix reuse and optional wall-clock pacing."""

    def __init__(self, args: argparse.Namespace, backend: Qwen3VLBackend | None = None) -> None:
        self.args = args
        self.paced_input = bool(args.paced_input)
        self.paced_input_speed = float(args.paced_input_speed)
        self.questions = load_evaluation_questions(
            args.streamingbench_root,
            args.tracks,
            manifest=args.manifest,
        )
        self.benchmark_variant = REALTIME_MANIFEST_VARIANT if args.manifest else LOCAL_CSV_VARIANT
        self.benchmark_manifest_sha256 = file_sha256(args.manifest) if args.manifest else None
        validation = validate_questions(self.questions)
        if validation["missing_videos"]:
            missing = validation["missing_videos"]
            raise FileNotFoundError(
                f"missing {len(missing)} StreamingBench videos; first missing: {missing[0]}"
            )
        self.backend = backend or Qwen3VLBackend(
            Qwen3VLBackendConfig(
                model_path=args.model,
                device=args.device,
                dtype=args.dtype,
                max_pixels=args.max_pixels,
                scorer_aware_early_stop=True,
                reduce_probe_attention=True,
                efficiency_profile=bool(args.efficiency_profile or self.paced_input),
            )
        )
        self.resources = ResourceConfig(
            average_visual_tokens=args.average_visual_tokens,
            average_kv_tokens=args.average_kv_tokens,
            kv_capacity=args.kv_capacity,
            recent_window=args.recent_window,
            fps=args.fps,
        )
        self.output = Path(args.output)
        metadata: dict[str, Any] = {
            "schema_version": 1,
            "benchmark": "StreamingBench",
            "benchmark_variant": self.benchmark_variant,
            "benchmark_manifest_sha256": self.benchmark_manifest_sha256,
            "evaluator": "streamingretake",
            "tracks": list(args.tracks),
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "fps": float(args.fps),
            "model": args.model,
            "dtype": args.dtype,
            "average_visual_tokens": args.average_visual_tokens,
            "average_kv_tokens": args.average_kv_tokens,
            "recent_window": args.recent_window,
            "kv_capacity": args.kv_capacity,
            "max_pixels": args.max_pixels,
            "decode_max_pixels": args.decode_max_pixels,
            "max_new_tokens": args.max_new_tokens,
            "prefetch_frames": args.prefetch_frames,
            "shard_strategy": args.shard_strategy,
        }
        if self.paced_input:
            metadata["paced_input_contract"] = PACED_INPUT_CONTRACT
            metadata["paced_input_speed"] = self.paced_input_speed

        if args.resume and self.output.is_file():
            self.result: dict[str, Any] = json.loads(self.output.read_text(encoding="utf-8"))
            for key in (
                "model",
                "benchmark_variant",
                "benchmark_manifest_sha256",
                "fps",
                "average_visual_tokens",
                "average_kv_tokens",
                "recent_window",
                "kv_capacity",
                "max_pixels",
            ):
                if self.result.get(key) != metadata[key]:
                    raise ValueError(f"cannot resume {self.output}: {key}={self.result.get(key)!r}, expected {metadata[key]!r}")
        else:
            self.result = {**metadata, "records": []}
            if self.paced_input:
                self.result["paced_videos"] = []

        if self.paced_input:
            self.paced_trace_output: Path | None = self.output.with_name(f"{self.output.stem}_paced_trace.json")
            if args.resume and self.paced_trace_output.is_file():
                self.paced_trace: dict[str, Any] | None = json.loads(
                    self.paced_trace_output.read_text(encoding="utf-8")
                )
            else:
                self.paced_trace = {
                    "schema_version": 1,
                    "contract": PACED_INPUT_CONTRACT,
                    "fps": float(args.fps),
                    "speed": self.paced_input_speed,
                    "videos": [],
                }
        else:
            self.paced_trace_output = None
            self.paced_trace = None

    def _prepared_frames(
        self,
        frames: Any,
        profiler: Any | None = None,
        paced_tracker: PacedInputTracker | None = None,
    ) -> Any:
        def prepare(item: tuple[float, Any]) -> tuple[float, Any, PacedPreparedArrival | None]:
            timestamp, image = item
            arrival = paced_tracker.await_arrival(timestamp) if paced_tracker is not None else None
            timing = None if profiler is None else profiler.begin("frame_prepare", synchronize_cuda=False)
            prepared = self.backend.prepare_frame(image)
            if profiler is not None:
                profiler.end(timing)
            paced_prepared = paced_tracker.mark_prepared(arrival) if paced_tracker is not None and arrival else None
            return timestamp, prepared, paced_prepared

        return prefetch_map(frames, prepare, self.args.prefetch_frames)

    def _record(
        self,
        question: StreamingBenchQuestion,
        prior: list[StreamingBenchQuestion],
        response: str,
        telemetry: dict[str, Any],
    ) -> dict[str, Any]:
        prediction = extract_prediction(response)
        record = asdict(question)
        record.update(
            {
                "response": response,
                "prediction": prediction,
                "correct": prediction == question.answer,
                "oracle_context_questions": len(prior) if question.track == "sqa" else 0,
                "streamingretake": telemetry,
            }
        )
        return record

    def _run_video(
        self,
        rows: list[tuple[StreamingBenchQuestion, list[StreamingBenchQuestion]]],
    ) -> None:
        latest_timestamp = max(question.timestamp_seconds for question, _ in rows)
        info, decoded_frames = iter_video_frames(
            rows[0][0].video_path,
            self.args.fps,
            self.args.decode_max_pixels,
            start_time=0.0,
            end_time=latest_timestamp,
        )
        scheduled = [
            (
                max(0.0, min(question.timestamp_seconds, info.duration) - 1.0 / self.args.fps),
                question,
                prior,
            )
            for question, prior in rows
        ]
        scheduled.sort(key=lambda item: (item[0], item[1].question_index))

        compressor = StreamingCompressor(
            self.backend,
            self.resources,
            efficiency_profile=bool(self.args.efficiency_profile or self.paced_input),
        )
        video_started = time.perf_counter()
        paced_tracker = (
            PacedInputTracker(fps=self.args.fps, speed=self.paced_input_speed, origin=video_started)
            if self.paced_input
            else None
        )
        frames = self._prepared_frames(decoded_frames, compressor.efficiency_profiler, paced_tracker)
        answered = 0
        last_timestamp: float | None = None

        def answer_question(
            activation: float,
            question: StreamingBenchQuestion,
            prior: list[StreamingBenchQuestion],
            *,
            features: Any | None = None,
            timestamp: float | None = None,
        ) -> None:
            prompt = build_prompt(question, prior)
            branch = compressor.fork()
            canonical_frames = branch.source_frame_count
            query_branch_frames = 0
            if features is not None:
                if timestamp is None:
                    raise AssertionError("query-aware features require a timestamp")
                branch.process_features(features, timestamp=timestamp, active_query=prompt)
                query_branch_frames = int(features.payload.get("source_frames", 1))
            response = branch.answer(prompt, max_new_tokens=self.args.max_new_tokens)
            wall_seconds = time.perf_counter() - video_started
            telemetry: dict[str, Any] = branch.telemetry()
            telemetry.update(
                {
                    "video_duration": info.duration,
                    "wall_seconds": wall_seconds,
                    "context_start": 0.0,
                    "context_end": min(question.timestamp_seconds, info.duration),
                    "query_activation": activation,
                    "fps": self.args.fps,
                    "canonical_frames_before_branch": canonical_frames,
                    "query_branch_frames": query_branch_frames,
                }
            )
            if self.args.efficiency_profile or self.paced_input:
                telemetry["wall_seconds_contract"] = "host wall through answer; telemetry collection excluded"
            self.result["records"].append(self._record(question, prior, response, telemetry))
            if not self.paced_input:
                _atomic_write_json(self.output, self.result)

        for timestamp, prepared, paced_prepared in frames:
            last_timestamp = timestamp
            consumer_started_at = time.perf_counter()
            answers_before_frame = answered
            encode_timing = compressor.efficiency_profiler.begin("frame_vision_encode")
            features = self.backend.encode_prepared_frame(prepared)
            compressor.efficiency_profiler.end(encode_timing)
            while answered < len(scheduled) and scheduled[answered][0] <= timestamp + 1e-6:
                activation, question, prior = scheduled[answered]
                answer_question(activation, question, prior, features=features, timestamp=timestamp)
                answered += 1
            if answered == len(scheduled):
                if paced_tracker is not None and paced_prepared is not None:
                    if getattr(self.backend, "device", None) is not None and self.backend.device.type == "cuda":
                        torch.cuda.synchronize(self.backend.device)
                    paced_tracker.record_completion(
                        paced_prepared,
                        consumer_started_at=consumer_started_at,
                        completed_at=time.perf_counter(),
                        answers=answered - answers_before_frame,
                    )
                break
            compressor.process_features(features, timestamp=timestamp, active_query=None)
            if paced_tracker is not None and paced_prepared is not None:
                if getattr(self.backend, "device", None) is not None and self.backend.device.type == "cuda":
                    torch.cuda.synchronize(self.backend.device)
                paced_tracker.record_completion(
                    paced_prepared,
                    consumer_started_at=consumer_started_at,
                    completed_at=time.perf_counter(),
                    answers=answered - answers_before_frame,
                )

        if answered != len(scheduled):
            if last_timestamp is None:
                raise RuntimeError(f"video decoder produced no frames for {rows[0][0].video_path}")
            for activation, question, prior in scheduled[answered:]:
                answer_question(activation, question, prior)
                answered += 1

        if paced_tracker is not None:
            summary = paced_tracker.summary()
            summary.update(
                {
                    "track": rows[0][0].track,
                    "sample_id": rows[0][0].sample_id,
                    "latest_question_timestamp_seconds": latest_timestamp,
                }
            )
            self.result["paced_videos"].append(summary)
            assert self.paced_trace is not None and self.paced_trace_output is not None
            self.paced_trace["videos"].append(
                {
                    "track": rows[0][0].track,
                    "sample_id": rows[0][0].sample_id,
                    "latest_question_timestamp_seconds": latest_timestamp,
                    "summary": summary,
                    "events": paced_tracker.trace(),
                }
            )
            _atomic_write_json(self.paced_trace_output, self.paced_trace)
            _atomic_write_json(self.output, self.result)

    def run(self) -> dict[str, Any]:
        requested_ids = set(self.args.question_ids or [])
        known_ids = {row.question_id for row in self.questions}
        unknown_ids = sorted(requested_ids - known_ids)
        if unknown_ids:
            raise ValueError(f"unknown StreamingBench question IDs: {unknown_ids}")

        assigned = assign_question_groups(
            self.questions,
            requested_ids,
            num_shards=self.args.num_shards,
            strategy=self.args.shard_strategy,
        )
        selected = assigned[self.args.shard_id]
        if self.args.limit:
            selected = selected[: self.args.limit]

        completed = {str(record["question_id"]) for record in self.result.get("records", [])}
        pending = [(question, prior) for question, prior in selected if question.question_id not in completed]
        pending_by_video: dict[tuple[str, int], list[tuple[StreamingBenchQuestion, list[StreamingBenchQuestion]]]] = {}
        for question, prior in pending:
            pending_by_video.setdefault((question.track, question.sample_id), []).append((question, prior))

        for position, ((track, sample_id), rows) in enumerate(pending_by_video.items(), start=1):
            print(
                f"[{position}/{len(pending_by_video)}] track={track} sample={sample_id} "
                f"pending_questions={len(rows)} latest_timestamp={max(row.timestamp_seconds for row, _ in rows):g}",
                flush=True,
            )
            self._run_video(rows)
        _atomic_write_json(self.output, self.result)
        return self.result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate StreamingReTAKE (Qwen3-VL-8B) on StreamingBench")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace model name or local path")
    parser.add_argument("--streamingbench-root", default=DEFAULT_STREAMINGBENCH, help="Path to StreamingBench root")
    parser.add_argument("--manifest", help="Optional JSON manifest for StreamingBench Real-Time")
    parser.add_argument("--output", default="outputs/streamingbench/streamingretake.json")
    parser.add_argument("--tracks", nargs="+", choices=tuple(TRACK_SPECS), default=list(DEFAULT_TRACKS))
    parser.add_argument("--question-ids", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-strategy", choices=SHARD_STRATEGIES, default=DEFAULT_SHARD_STRATEGY)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--average-visual-tokens", type=int, default=72, help="Per-frame visual budget B")
    parser.add_argument("--average-kv-tokens", type=float, default=24.0, help="Long-term retention rate K")
    parser.add_argument("--recent-window", type=int, default=32, help="Recent window size W")
    parser.add_argument("--kv-capacity", type=int, default=4096, help="Long-term / answer KV capacity M_KV")
    parser.add_argument("--max-pixels", type=int, default=357376)
    parser.add_argument("--decode-max-pixels", type=int, default=552960)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prefetch-frames", type=int, default=8)
    parser.add_argument("--efficiency-profile", action="store_true", help="Record per-stage GPU/host latencies")
    parser.add_argument("--paced-input", action="store_true", help="Run wall-clock-paced real-time stream benchmark")
    parser.add_argument("--paced-input-speed", type=float, default=1.0, help="Pacing speed multiplier (1.0 = real-time)")
    args = parser.parse_args(argv)
    if not 0 <= args.shard_id < args.num_shards:
        parser.error("require 0 <= shard-id < num-shards")
    if args.limit < 0 or args.prefetch_frames < 1:
        parser.error("limit must be nonnegative and prefetch-frames must be positive")
    if not math.isfinite(args.paced_input_speed) or args.paced_input_speed <= 0:
        parser.error("paced-input-speed must be finite and positive")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.validate_only:
        questions = load_evaluation_questions(
            args.streamingbench_root,
            args.tracks,
            manifest=args.manifest,
        )
        report = validate_questions(questions)
        print(
            json.dumps(
                {
                    **report,
                    "benchmark_variant": REALTIME_MANIFEST_VARIANT if args.manifest else LOCAL_CSV_VARIANT,
                    "benchmark_manifest_sha256": file_sha256(args.manifest) if args.manifest else None,
                    "tracks": list(args.tracks),
                },
                indent=2,
            )
        )
        if report["missing_videos"]:
            raise SystemExit(1)
        return
    StreamingBenchRunner(args).run()


if __name__ == "__main__":
    main()
