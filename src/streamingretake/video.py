from __future__ import annotations

import math
import queue
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar, cast

from PIL import Image
from torchcodec.decoders import VideoDecoder  # pyright: ignore[reportPrivateImportUsage]


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


@dataclass(frozen=True)
class _PrefetchError:
    error: Exception


def prefetch_map(
    values: Iterable[InputT],
    transform: Callable[[InputT], OutputT],
    capacity: int,
) -> Iterator[OutputT]:
    """Apply CPU preparation in order on a bounded producer thread."""

    if capacity < 1:
        raise ValueError(f"prefetch capacity must be positive, got {capacity}")

    def iterator() -> Iterator[OutputT]:
        items: queue.Queue[object] = queue.Queue(maxsize=capacity)
        finished = object()
        stop = threading.Event()

        def offer(value: object) -> bool:
            while not stop.is_set():
                try:
                    items.put(value, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def produce() -> None:
            source = iter(values)
            try:
                for value in source:
                    if not offer(transform(value)):
                        return
            except Exception as error:
                offer(_PrefetchError(error))
            finally:
                close = getattr(source, "close", None)
                if callable(close):
                    close()
                offer(finished)

        producer = threading.Thread(target=produce, name="streamingretake-frame-prefetch", daemon=True)
        producer.start()
        try:
            while True:
                value = items.get()
                if value is finished:
                    break
                if isinstance(value, _PrefetchError):
                    raise value.error
                yield cast(OutputT, value)
        finally:
            stop.set()
            producer.join(timeout=2.0)

    return iterator()


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    width: int
    height: int
    output_width: int
    output_height: int


def inspect_video(path: str | Path, max_pixels: int) -> VideoInfo:
    decoder = VideoDecoder(str(path), device="cpu", seek_mode="approximate")
    metadata = decoder.metadata
    duration = float(metadata.duration_seconds or metadata.duration_seconds_from_header or 0.0)
    width = int(metadata.width or 0)
    height = int(metadata.height or 0)
    if duration <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"invalid video metadata for {path}: duration={duration}, size={width}x{height}")
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    output_width = max(2, int(width * scale) // 2 * 2)
    output_height = max(2, int(height * scale) // 2 * 2)
    return VideoInfo(duration, width, height, output_width, output_height)


def iter_video_frames(
    path: str | Path,
    fps: float,
    max_pixels: int,
    *,
    output_size: tuple[int, int] | None = None,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> tuple[VideoInfo, Iterator[tuple[float, Image.Image]]]:
    """Decode sequentially through one FFmpeg process, retaining one frame at a time."""

    path = Path(path)
    info = inspect_video(path, max_pixels)
    if start_time < 0:
        raise ValueError(f"start_time must be nonnegative, got {start_time}")
    effective_end = info.duration if end_time is None else min(float(end_time), info.duration)
    if effective_end <= start_time:
        raise ValueError(
            f"video interval must have positive duration, got start_time={start_time} and end_time={effective_end}"
        )
    if output_size is not None:
        output_width, output_height = output_size
        if output_width <= 0 or output_height <= 0:
            raise ValueError(f"output dimensions must be positive, got {output_width}x{output_height}")
        info = VideoInfo(
            duration=info.duration,
            width=info.width,
            height=info.height,
            output_width=output_width,
            output_height=output_height,
        )

    def iterator() -> Iterator[tuple[float, Image.Image]]:
        command = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(path),
        ]
        if start_time > 0:
            command.extend(["-ss", f"{start_time:.9f}"])
        if start_time > 0 or end_time is not None:
            command.extend(["-t", f"{effective_end - start_time:.9f}"])
        command.extend(
            [
                "-vf",
                f"fps={fps},scale={info.output_width}:{info.output_height}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
        )
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if process.stdout is None or process.stderr is None:
            process.kill()
            raise RuntimeError("failed to open FFmpeg pipes")
        stderr_pipe = process.stderr
        stderr_limit = 1 << 20
        stderr_buffer = bytearray()
        stderr_truncated = False

        def drain_stderr() -> None:
            nonlocal stderr_truncated
            while True:
                chunk = stderr_pipe.read(8192)
                if not chunk:
                    break
                remaining = stderr_limit - len(stderr_buffer)
                if remaining > 0:
                    stderr_buffer.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    stderr_truncated = True

        stderr_thread = threading.Thread(target=drain_stderr, name="streamingretake-ffmpeg-stderr", daemon=True)
        stderr_thread.start()
        frame_bytes = info.output_width * info.output_height * 3
        index = 0
        consumed_to_eof = False
        try:
            while True:
                chunks = bytearray()
                while len(chunks) < frame_bytes:
                    block = process.stdout.read(frame_bytes - len(chunks))
                    if not block:
                        break
                    chunks.extend(block)
                if not chunks:
                    consumed_to_eof = True
                    break
                if len(chunks) != frame_bytes:
                    raise RuntimeError(f"FFmpeg returned a truncated frame ({len(chunks)}/{frame_bytes} bytes)")
                image = Image.frombytes("RGB", (info.output_width, info.output_height), bytes(chunks))
                yield start_time + index / fps, image
                index += 1
        finally:
            process.stdout.close()
            if not consumed_to_eof and process.poll() is None:
                process.terminate()
            return_code = process.wait()
            stderr_thread.join()
            error = stderr_buffer.decode("utf-8", errors="replace").strip()
            if stderr_truncated:
                error += "\n[FFmpeg stderr truncated after 1048576 bytes]"
            stderr_pipe.close()
            if return_code and not error:
                error = f"exit status {return_code}"
            if consumed_to_eof and return_code:
                raise RuntimeError(f"FFmpeg failed for {path}: {error}")

    return info, iterator()
