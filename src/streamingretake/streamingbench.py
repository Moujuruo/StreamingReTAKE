from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .answer_prompt import DEFAULT_ANSWER_PROMPT_STYLE, AnswerPromptStyle

DEFAULT_STREAMINGBENCH = "data/StreamingBench"
DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_TRACKS = ("real",)


@dataclass(frozen=True)
class TrackSpec:
    csv_name: str
    video_family: str
    task_filter: str | None = None


TRACK_SPECS = {
    "real": TrackSpec("Real_Time_Visual_Understanding.csv", "Real-Time Visual Understanding"),
    "acu": TrackSpec(
        "Contextual_Understanding.csv",
        "Anomaly Context Understanding",
        "Anomaly Context Understanding",
    ),
    "mcu": TrackSpec(
        "Contextual_Understanding.csv",
        "Misleading Context Understanding",
        "Misleading Context Recognition",
    ),
    "sqa": TrackSpec("Sequential_Question_Answering.csv", "Sequential Question Answering"),
}

REALTIME_MANIFEST_VARIANT = "realtime_manifest_v1"
LOCAL_CSV_VARIANT = "local_csv_v1"
REALTIME_MANIFEST_TASK_MAP = {
    "Action Recognition": "Action Perception",
    "Attribute Recognition": "Attribute Perception",
    "Object Recognition": "Object Perception",
}


REGULAR_PROMPT = """You are an advanced video question-answering AI assistant. You have been provided with some frames from the video and a multiple-choice question related to the video. Your task is to carefully analyze the video and provide the best answer to question, choosing from the four options provided. Respond with only the letter (A, B, C, or D) of the correct option.

Question: {question}

Options:
{option_a}
{option_b}
{option_c}
{option_d}

The best option is:"""


SQA_PROMPT = """You are an advanced video question-answering AI assistant. You have been provided with a video and a multiple-choice question related to the video. Your task is to carefully analyze the video and the provided context to answer the question, choosing from the four options provided. Respond with only the letter (A, B, C, or D) of the correct option.

{context}

Here is the question. Answer it and don't confuse it with the previous conversation.
Question: {question}

Options:
{option_a}
{option_b}
{option_c}
{option_d}

The best option is:"""


@dataclass(frozen=True)
class StreamingBenchQuestion:
    track: str
    sample_id: int
    question_index: int
    question_id: str
    task_type: str
    question: str
    time_stamp: str
    timestamp_seconds: float
    answer: str
    options: tuple[str, str, str, str]
    video_path: str


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def parse_timestamp(value: str) -> float:
    try:
        parts = [int(part) for part in value.split(":")]
    except ValueError as error:
        raise ValueError(f"invalid StreamingBench timestamp: {value!r}") from error
    if not 2 <= len(parts) <= 3 or any(part < 0 for part in parts):
        raise ValueError(f"invalid StreamingBench timestamp: {value!r}")
    return float(sum(part * 60**index for index, part in enumerate(reversed(parts))))


def _parse_options(value: str, question_id: str) -> tuple[str, str, str, str]:
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"invalid options for {question_id}: {value!r}") from error
    if not isinstance(parsed, list) or len(parsed) != 4 or not all(isinstance(option, str) for option in parsed):
        raise ValueError(f"expected four string options for {question_id}, got {parsed!r}")
    labels = ("A", "B", "C", "D")
    normalized = tuple(
        option if option.lstrip().startswith(f"{label}.") else f"{label}. {option}"
        for label, option in zip(labels, parsed)
    )
    return cast(tuple[str, str, str, str], normalized)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_realtime_manifest_questions(
    root: str | Path,
    manifest: str | Path,
) -> list[StreamingBenchQuestion]:
    """Load StreamingBench Real-Time questions from a JSON manifest."""

    root = Path(root)
    manifest = Path(manifest)
    if not manifest.is_file():
        raise FileNotFoundError(f"StreamingBench manifest not found: {manifest}")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError("StreamingBench manifest must contain a list of videos")

    questions: list[StreamingBenchQuestion] = []
    sample_ids: set[int] = set()
    for video_index, video in enumerate(payload):
        if not isinstance(video, dict):
            raise TypeError(f"manifest video entry {video_index} must be an object")
        source_path = str(video.get("video_path", ""))
        match = re.search(r"sample_(\d+)_real[.]mp4$", source_path)
        if match is None:
            raise ValueError(f"cannot parse Real-Time sample ID from {source_path!r}")
        sample_id = int(match.group(1))
        if sample_id in sample_ids:
            raise ValueError(f"duplicate Real-Time sample ID: {sample_id}")
        sample_ids.add(sample_id)
        conversations = video.get("conversations")
        if not isinstance(conversations, list) or not conversations:
            raise ValueError(f"manifest sample {sample_id} has no conversations")
        video_path = root / "videos" / TRACK_SPECS["real"].video_family / f"sample_{sample_id}" / "video.mp4"

        for question_index, conversation in enumerate(conversations, start=1):
            if not isinstance(conversation, dict):
                raise TypeError(f"manifest sample {sample_id} question {question_index} must be an object")
            question_id = f"Real-Time_sample_{sample_id}_{question_index}"
            question = str(conversation.get("question", "")).strip()
            choices = conversation.get("choices")
            answer_text = conversation.get("answer")
            task = str(conversation.get("task", "")).strip()
            if not question:
                raise ValueError(f"empty question in {question_id}")
            if not isinstance(choices, list) or len(choices) != 4 or not all(
                isinstance(choice, str) for choice in choices
            ):
                raise ValueError(f"expected four string choices for {question_id}, got {choices!r}")
            if not isinstance(answer_text, str) or answer_text not in choices:
                raise ValueError(f"manifest answer is not one of the choices for {question_id}")
            if not task:
                raise ValueError(f"empty task in {question_id}")
            try:
                timestamp_seconds = float(conversation["end_time"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid manifest end_time for {question_id}") from error
            if timestamp_seconds < 0:
                raise ValueError(f"negative manifest end_time for {question_id}")
            time_stamp = str(conversation.get("time_stamp", "")).strip()
            if not time_stamp:
                seconds = int(timestamp_seconds)
                time_stamp = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
            labels = ("A", "B", "C", "D")
            normalized_options = tuple(
                choice if choice.lstrip().startswith(f"{label}.") else f"{label}. {choice}"
                for label, choice in zip(labels, choices)
            )
            questions.append(
                StreamingBenchQuestion(
                    track="real",
                    sample_id=sample_id,
                    question_index=question_index,
                    question_id=question_id,
                    task_type=REALTIME_MANIFEST_TASK_MAP.get(task, task),
                    question=question,
                    time_stamp=time_stamp,
                    timestamp_seconds=timestamp_seconds,
                    answer=labels[choices.index(answer_text)],
                    options=cast(tuple[str, str, str, str], normalized_options),
                    video_path=str(video_path),
                )
            )

    questions.sort(key=lambda row: (row.sample_id, row.question_index))
    question_ids = [row.question_id for row in questions]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("duplicate question IDs in StreamingBench manifest")
    return questions


def load_evaluation_questions(
    root: str | Path,
    tracks: Iterable[str],
    manifest: str | Path | None = None,
) -> list[StreamingBenchQuestion]:
    requested_tracks = list(tracks)
    if manifest:
        if requested_tracks != ["real"]:
            raise ValueError("the Real-Time JSON manifest requires exactly --tracks real")
        return load_realtime_manifest_questions(root, manifest)
    return load_questions(root, requested_tracks)


def _sample_and_question_index(question_id: str) -> tuple[int, int]:
    match = re.search(r"sample_(\d+)_(\d+)$", question_id, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"cannot parse sample/question index from {question_id!r}")
    return int(match.group(1)), int(match.group(2))


def load_questions(root: str | Path, tracks: Iterable[str] = DEFAULT_TRACKS) -> list[StreamingBenchQuestion]:
    root = Path(root)
    requested_tracks = list(tracks)
    if not requested_tracks:
        raise ValueError("at least one StreamingBench track is required")
    if len(requested_tracks) != len(set(requested_tracks)):
        raise ValueError(f"duplicate StreamingBench tracks: {requested_tracks}")

    questions: list[StreamingBenchQuestion] = []
    for track in requested_tracks:
        spec = TRACK_SPECS.get(track)
        if spec is None:
            raise ValueError(f"unsupported StreamingBench track: {track}")
        csv_path = root / "StreamingBench" / spec.csv_name
        if not csv_path.is_file():
            raise FileNotFoundError(f"StreamingBench annotations not found: {csv_path}")
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            if spec.task_filter is not None and row.get("task_type") != spec.task_filter:
                continue
            question_id = row["question_id"].strip()
            sample_id, question_index = _sample_and_question_index(question_id)
            answer = row["answer"].strip().upper()
            if answer not in {"A", "B", "C", "D"}:
                raise ValueError(f"invalid answer for {question_id}: {answer!r}")
            video_path = root / "videos" / spec.video_family / f"sample_{sample_id}" / "video.mp4"
            questions.append(
                StreamingBenchQuestion(
                    track=track,
                    sample_id=sample_id,
                    question_index=question_index,
                    question_id=question_id,
                    task_type=row["task_type"].strip(),
                    question=row["question"].strip(),
                    time_stamp=row["time_stamp"].strip(),
                    timestamp_seconds=parse_timestamp(row["time_stamp"].strip()),
                    answer=answer,
                    options=_parse_options(row["options"], question_id),
                    video_path=str(video_path),
                )
            )

    track_positions = {track: index for index, track in enumerate(requested_tracks)}
    questions.sort(key=lambda row: (track_positions[row.track], row.sample_id, row.question_index))
    question_ids = [row.question_id for row in questions]
    if len(question_ids) != len(set(question_ids)):
        duplicates = sorted(question_id for question_id in set(question_ids) if question_ids.count(question_id) > 1)
        raise ValueError(f"duplicate StreamingBench question IDs: {duplicates[:20]}")
    return questions


def group_questions(
    questions: Iterable[StreamingBenchQuestion],
) -> list[tuple[tuple[str, int], list[StreamingBenchQuestion]]]:
    grouped: dict[tuple[str, int], list[StreamingBenchQuestion]] = defaultdict(list)
    order: list[tuple[str, int]] = []
    for question in questions:
        key = (question.track, question.sample_id)
        if key not in grouped:
            order.append(key)
        grouped[key].append(question)
    return [(key, grouped[key]) for key in order]


def validate_questions(questions: Iterable[StreamingBenchQuestion]) -> dict[str, Any]:
    questions = list(questions)
    groups = group_questions(questions)
    missing_videos = sorted({row.video_path for row in questions if not Path(row.video_path).is_file()})
    per_track: dict[str, dict[str, int | float]] = {}
    for track in dict.fromkeys(row.track for row in questions):
        rows = [row for row in questions if row.track == track]
        per_track[track] = {
            "questions": len(rows),
            "videos": len({row.sample_id for row in rows}),
            "max_timestamp_seconds": max(row.timestamp_seconds for row in rows),
        }
    return {
        "questions": len(questions),
        "videos": len(groups),
        "per_track": per_track,
        "missing_videos": missing_videos,
    }


def validate_dataset(root: str | Path, tracks: Iterable[str] = DEFAULT_TRACKS) -> dict[str, Any]:
    return validate_questions(load_questions(root, tracks))


def build_prompt(
    question: StreamingBenchQuestion,
    prior_questions: Iterable[StreamingBenchQuestion] = (),
    *,
    answer_prompt_style: AnswerPromptStyle = DEFAULT_ANSWER_PROMPT_STYLE,
) -> str:
    if answer_prompt_style != DEFAULT_ANSWER_PROMPT_STYLE:
        raise ValueError(f"unsupported answer prompt style: {answer_prompt_style}")
    values = {
        "question": question.question,
        "option_a": question.options[0],
        "option_b": question.options[1],
        "option_c": question.options[2],
        "option_d": question.options[3],
    }
    if question.track != "sqa":
        return REGULAR_PROMPT.format(**values)

    prior = list(prior_questions)
    context = ""
    if prior:
        context = (
            "Here are the contextual information related to the video. Please answer the questions based on the "
            "contextual information: "
        )
        for row in prior:
            context += (
                f"At timestamp {row.time_stamp}, the following question and answer occurred: "
                f"Question: {row.question}; Options: {', '.join(row.options)}; Answer: {row.answer}; "
            )
    return SQA_PROMPT.format(context=context, **values)


def extract_prediction(response: str) -> str:
    if not response:
        return ""
    first = response[0].upper()
    return first if first in {"A", "B", "C", "D"} else ""
