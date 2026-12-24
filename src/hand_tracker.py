"""Encapsulamento do MediaPipe Hands para rastreamento local da mão direita."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from gesture_engine import FingerState


@dataclass(frozen=True)
class HandResult:
    """Resultado processado da detecção de uma única mão."""

    landmarks_norm: list[tuple[float, float, float]]
    landmarks_px: list[tuple[int, int]]
    fingers: FingerState
    index_tip: tuple[int, int]
    palm_center: tuple[int, int]
    handedness: str


def detect_fingers(
    landmarks_norm: list[tuple[float, float, float]],
    handedness: str = "Right",
) -> FingerState:
    """Estima quais dedos estão estendidos a partir dos 21 landmarks.

    Considera imagem já espelhada (`cv2.flip(frame, 1)`), com a palma
    voltada para a webcam.
    """
    if len(landmarks_norm) < 21:
        return FingerState()

    wrist_x = landmarks_norm[0][0]
    thumb_tip_x = landmarks_norm[4][0]
    thumb_ip_x = landmarks_norm[3][0]
    pinky_mcp_x = landmarks_norm[17][0]

    # Para palma espelhada, o polegar estendido se afasta do lado oposto ao mindinho.
    if pinky_mcp_x >= wrist_x:
        thumb_extended = thumb_tip_x < thumb_ip_x
    elif handedness.lower() == "right":
        thumb_extended = thumb_tip_x > thumb_ip_x
    else:
        thumb_extended = thumb_tip_x > thumb_ip_x

    index_extended = landmarks_norm[8][1] < landmarks_norm[6][1]
    middle_extended = landmarks_norm[12][1] < landmarks_norm[10][1]
    ring_extended = landmarks_norm[16][1] < landmarks_norm[14][1]
    pinky_extended = landmarks_norm[20][1] < landmarks_norm[18][1]

    return FingerState(
        thumb=thumb_extended,
        index=index_extended,
        middle=middle_extended,
        ring=ring_extended,
        pinky=pinky_extended,
    )


def _compute_palm_center(landmarks_px: list[tuple[int, int]]) -> tuple[int, int]:
    """Calcula o centro aproximado da palma pelos landmarks base."""
    indices = (0, 5, 9, 13, 17)
    cx = int(round(sum(landmarks_px[i][0] for i in indices) / len(indices)))
    cy = int(round(sum(landmarks_px[i][1] for i in indices) / len(indices)))
    return cx, cy


class HandTracker:
    """Rastreia até 1 mão usando MediaPipe (Tasks API ou Solutions API)."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.6,
        model_path: Path | None = None,
    ) -> None:
        """Inicializa o detector compatível com a versão instalada do MediaPipe."""
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self._hands = None
        self._landmarker = None
        self._last_timestamp_ms = -1

        if self._use_solutions:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            return

        if model_path is None or not Path(model_path).exists():
            expected = str(model_path) if model_path is not None else "models/hand_landmarker.task"
            raise FileNotFoundError(
                "Modelo MediaPipe Tasks não encontrado em "
                f"'{expected}'. No MediaPipe {mp.__version__}, baixe "
                "'hand_landmarker.task' e salve nesse caminho."
            )

        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandResult | None:
        """Processa um frame BGR espelhado e retorna os landmarks da mão."""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self._use_solutions and self._hands is not None:
            result = self._hands.process(rgb)
            if not result.multi_hand_landmarks:
                return None

            raw_landmarks = result.multi_hand_landmarks[0].landmark
            landmarks_norm = [(lm.x, lm.y, lm.z) for lm in raw_landmarks]
            handedness = "Right"
            if result.multi_handedness:
                handedness = result.multi_handedness[0].classification[0].label
        else:
            if self._landmarker is None:
                return None
            safe_ts = max(timestamp_ms, self._last_timestamp_ms + 1)
            self._last_timestamp_ms = safe_ts
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, safe_ts)
            if not result.hand_landmarks:
                return None

            raw_landmarks = result.hand_landmarks[0]
            landmarks_norm = [(lm.x, lm.y, lm.z) for lm in raw_landmarks]
            handedness = "Right"
            if result.handedness and result.handedness[0]:
                handedness = result.handedness[0][0].category_name or "Right"

        landmarks_px = [
            (
                int(min(max(x * width, 0), width - 1)),
                int(min(max(y * height, 0), height - 1)),
            )
            for x, y, _ in landmarks_norm
        ]
        fingers = detect_fingers(landmarks_norm, handedness=handedness)

        return HandResult(
            landmarks_norm=landmarks_norm,
            landmarks_px=landmarks_px,
            fingers=fingers,
            index_tip=landmarks_px[8],
            palm_center=_compute_palm_center(landmarks_px),
            handedness=handedness,
        )

    def close(self) -> None:
        """Libera recursos internos do detector MediaPipe."""
        if self._hands is not None:
            self._hands.close()
        if self._landmarker is not None:
            self._landmarker.close()
