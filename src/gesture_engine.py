"""Máquina de estados pura de gestos, dwell e cooldown (sem cv2/mediapipe)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class GestureMode(str, Enum):
    """Estados ativos de interação do AirCanvas Solo."""

    IDLE = "IDLE"
    DRAW = "DRAW"
    MOVE = "MOVE"
    ERASE = "ERASE"
    SELECT = "SELECT"


@dataclass(frozen=True)
class FingerState:
    """Estado binário de extensão de cada dedo da mão."""

    thumb: bool = False
    index: bool = False
    middle: bool = False
    ring: bool = False
    pinky: bool = False


@dataclass(frozen=True)
class EngineOutput:
    """Saída determinística de um passo da máquina de estados."""

    mode: GestureMode
    action: str | None = None
    hovered_button: str | None = None
    dwell_progress: float = 0.0
    cooldown_active: bool = False


def classify_gesture(fingers: FingerState | None) -> GestureMode:
    """Classifica o gesto base exclusivamente a partir dos dedos estendidos.

    Regras:
    - Palma aberta (5 dedos) -> ERASE
    - Indicador + médio -> MOVE
    - Somente indicador -> DRAW
    - Caso contrário -> IDLE
    """
    if fingers is None:
        return GestureMode.IDLE

    if (
        fingers.thumb
        and fingers.index
        and fingers.middle
        and fingers.ring
        and fingers.pinky
    ):
        return GestureMode.ERASE

    if fingers.index and fingers.middle and not fingers.ring and not fingers.pinky:
        return GestureMode.MOVE

    if fingers.index and not fingers.middle and not fingers.ring and not fingers.pinky:
        return GestureMode.DRAW

    return GestureMode.IDLE


class GestureEngine:
    """Gerencia modo de gesto, seleção por dwell e bloqueio por cooldown."""

    def __init__(
        self,
        dwell_ms_default: int = 500,
        dwell_ms_overrides: Mapping[str, int] | None = None,
        cooldown_ms: int = 800,
    ) -> None:
        """Inicializa os parâmetros temporais da máquina de estados."""
        self.dwell_ms_default = dwell_ms_default
        self.dwell_ms_overrides: dict[str, int] = dict(dwell_ms_overrides or {})
        self.cooldown_ms = cooldown_ms

        self._hovered_button: str | None = None
        self._dwell_start_ms: int | None = None
        self._cooldown_until_ms: int = 0

    def reset_dwell(self) -> None:
        """Zera o progresso de seleção por dwell atual."""
        self._hovered_button = None
        self._dwell_start_ms = None

    def _required_dwell_ms(self, button_id: str) -> int:
        """Retorna o tempo de dwell exigido para um botão específico."""
        return self.dwell_ms_overrides.get(button_id, self.dwell_ms_default)

    def update(
        self,
        fingers: FingerState | None,
        position: tuple[int, int] | None,
        now_ms: int,
        hit_button: str | None = None,
    ) -> EngineOutput:
        """Atualiza o estado com a leitura atual da mão e retorna ação/modo."""
        cooldown_active = now_ms < self._cooldown_until_ms

        if fingers is None or position is None:
            self.reset_dwell()
            return EngineOutput(
                mode=GestureMode.IDLE,
                action=None,
                hovered_button=None,
                dwell_progress=0.0,
                cooldown_active=cooldown_active,
            )

        base_mode = classify_gesture(fingers)

        if hit_button is not None and not cooldown_active:
            if hit_button != self._hovered_button or self._dwell_start_ms is None:
                self._hovered_button = hit_button
                self._dwell_start_ms = now_ms

            elapsed = max(0, now_ms - self._dwell_start_ms)
            required = max(1, self._required_dwell_ms(hit_button))
            progress = min(1.0, elapsed / required)

            if elapsed >= required:
                triggered_action = hit_button
                self._cooldown_until_ms = now_ms + self.cooldown_ms
                self.reset_dwell()
                return EngineOutput(
                    mode=GestureMode.SELECT,
                    action=triggered_action,
                    hovered_button=None,
                    dwell_progress=1.0,
                    cooldown_active=True,
                )

            return EngineOutput(
                mode=GestureMode.SELECT,
                action=None,
                hovered_button=hit_button,
                dwell_progress=progress,
                cooldown_active=False,
            )

        self.reset_dwell()
        return EngineOutput(
            mode=base_mode,
            action=None,
            hovered_button=hit_button,
            dwell_progress=0.0,
            cooldown_active=cooldown_active,
        )
