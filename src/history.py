"""24-frame causal observation buffer with repeat-first reset semantics for B0-L."""
from collections import deque
import numpy as np


class FrameHistory:
    def __init__(self, frame_dim: int, n_stack: int = 24):
        frame_dim, n_stack = int(frame_dim), int(n_stack)
        if frame_dim <= 0 or n_stack <= 0:
            raise ValueError("Positive dimensions required")
        self.frame_dim = frame_dim
        self.n_stack = n_stack
        self.frames = deque(maxlen=n_stack)
        self.appended = 0

    def _check(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (self.frame_dim,):
            raise ValueError(f"Frame shape {frame.shape} != {(self.frame_dim,)}")
        if not np.isfinite(frame).all():
            raise ValueError("Non-finite observation frame")
        return frame.copy()

    def reset(self, first_frame):
        frame = self._check(first_frame)
        self.frames.clear()
        for _ in range(self.n_stack):
            self.frames.append(frame.copy())
        self.appended = 0
        return self.observation()

    def append(self, frame):
        if len(self.frames) != self.n_stack:
            raise RuntimeError("Call reset() before append()")
        self.frames.append(self._check(frame))
        self.appended += 1
        return self.observation()

    def observation(self):
        if len(self.frames) != self.n_stack:
            raise RuntimeError("Call reset() before observation()")
        return np.concatenate(list(self.frames)).astype(np.float32)
