from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceConfig:
    """Core resource bounds for StreamingReTAKE: (B, K, M_KV, W, fps).

    Defaults correspond to the Qwen3-VL-8B 2-FPS reference setting.
    """

    average_visual_tokens: int = 72
    average_kv_tokens: float = 24.0
    kv_capacity: int = 4096
    recent_window: int = 32
    fps: float = 2.0

    def __post_init__(self) -> None:
        if self.average_visual_tokens < 1:
            raise ValueError("average_visual_tokens must be positive")
        if self.average_kv_tokens < 0:
            raise ValueError("average_kv_tokens cannot be negative")
        if self.kv_capacity < 1:
            raise ValueError("kv_capacity must be positive")
        if self.recent_window < 1:
            raise ValueError("recent_window must be positive")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
