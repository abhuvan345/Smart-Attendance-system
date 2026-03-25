import platform
from typing import List, Optional, Tuple

import cv2


def _backend_candidates(preferred_backend: Optional[int] = None) -> List[Tuple[str, int]]:
    """Return OpenCV camera backends in a practical fallback order."""
    candidates: List[Tuple[str, int]] = []

    if preferred_backend is not None:
        candidates.append((f"CUSTOM_{preferred_backend}", preferred_backend))

    system_name = platform.system().lower()
    if system_name == "windows":
        ordered_names = ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"]
    else:
        ordered_names = ["CAP_V4L2", "CAP_ANY"]

    for name in ordered_names:
        if hasattr(cv2, name):
            value = getattr(cv2, name)
            if value not in [backend for _, backend in candidates]:
                candidates.append((name, value))

    return candidates


def open_camera_with_fallback(
    preferred_index: int = 0,
    max_index: int = 3,
    preferred_backend: Optional[int] = None,
):
    """Open a webcam by trying common backend/index combinations."""
    if max_index < preferred_index:
        max_index = preferred_index

    indexes = [preferred_index] + [i for i in range(max_index + 1) if i != preferred_index]
    attempted = []

    for backend_name, backend_value in _backend_candidates(preferred_backend):
        for index in indexes:
            cap = cv2.VideoCapture(index, backend_value)
            if not cap.isOpened():
                cap.release()
                attempted.append(f"{backend_name}@{index}")
                continue

            # Validate that this stream can actually deliver frames.
            ret, _ = cap.read()
            if not ret:
                cap.release()
                attempted.append(f"{backend_name}@{index}")
                continue

            return cap, index, backend_name

    tried_text = ", ".join(attempted) if attempted else "no backend/index combinations"
    raise RuntimeError(
        "Could not open webcam with fallback strategy. "
        f"Tried: {tried_text}. "
        "Close other camera apps and check OS camera permissions."
    )
