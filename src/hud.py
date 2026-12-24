"""Renderização da barra superior (HUD), hit-testing e feedback visual."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import config
from gesture_engine import GestureMode


@dataclass(frozen=True)
class ButtonSpec:
    """Definição geométrica e funcional de um botão da barra superior."""

    id: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    kind: str  # "color" | "thickness" | "action"
    dwell_ms: int
    color_bgr: tuple[int, int, int] | None = None
    thickness_px: int | None = None

    def contains(self, point: tuple[int, int]) -> bool:
        """Retorna True se o ponto (x, y) estiver dentro do botão."""
        x, y = point
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class HudState:
    """Estado visual atual exibido no HUD."""

    mode: GestureMode
    active_color_bgr: tuple[int, int, int]
    active_thickness_px: int
    eraser_active: bool
    hovered_button: str | None = None
    dwell_progress: float = 0.0
    cooldown_active: bool = False
    toast_message: str | None = None


class HUD:
    """Barra superior interativa por dwell, badge de estado e cursor."""

    def __init__(self, frame_width: int, toolbar_height: int = config.TOOLBAR_HEIGHT) -> None:
        """Constrói o layout responsivo dos botões na barra superior."""
        self.frame_width = frame_width
        self.toolbar_height = toolbar_height
        self.buttons: list[ButtonSpec] = self._build_buttons()
        self._button_map: dict[str, ButtonSpec] = {btn.id: btn for btn in self.buttons}

    def _build_buttons(self) -> list[ButtonSpec]:
        """Calcula retângulos de cores, espessuras e botões de ação."""
        buttons: list[ButtonSpec] = []
        pad_y = 14
        y1 = pad_y
        y2 = self.toolbar_height - pad_y
        x = 18
        gap = 10

        swatch_w = 56
        for opt in config.COLOR_OPTIONS:
            buttons.append(
                ButtonSpec(
                    id=opt.id,
                    label=opt.name,
                    x1=x,
                    y1=y1,
                    x2=x + swatch_w,
                    y2=y2,
                    kind="color",
                    dwell_ms=config.DWELL_MS_DEFAULT,
                    color_bgr=opt.bgr,
                )
            )
            x += swatch_w + gap

        x += 12
        thick_w = 54
        for opt in config.THICKNESS_OPTIONS:
            buttons.append(
                ButtonSpec(
                    id=opt.id,
                    label=opt.label,
                    x1=x,
                    y1=y1,
                    x2=x + thick_w,
                    y2=y2,
                    kind="thickness",
                    dwell_ms=config.DWELL_MS_DEFAULT,
                    thickness_px=opt.px,
                )
            )
            x += thick_w + gap

        actions = (
            (config.ACTION_ERASER, config.DWELL_MS_DEFAULT),
            (config.ACTION_UNDO, config.DWELL_MS_DEFAULT),
            (config.ACTION_CLEAR, config.DWELL_MS_CLEAR),
            (config.ACTION_SAVE, config.DWELL_MS_DEFAULT),
        )

        right_x = self.frame_width - 18
        action_w = 128
        action_specs: list[ButtonSpec] = []
        for label, dwell_ms in reversed(actions):
            x2 = right_x
            x1 = x2 - action_w
            action_specs.append(
                ButtonSpec(
                    id=label,
                    label=label,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    kind="action",
                    dwell_ms=dwell_ms,
                )
            )
            right_x = x1 - gap

        buttons.extend(reversed(action_specs))
        return buttons

    def dwell_overrides(self) -> dict[str, int]:
        """Retorna mapa id -> dwell_ms para configurar o GestureEngine."""
        return {
            btn.id: btn.dwell_ms
            for btn in self.buttons
            if btn.dwell_ms != config.DWELL_MS_DEFAULT
        }

    def get_button(self, button_id: str) -> ButtonSpec | None:
        """Obtém o ButtonSpec pelo identificador."""
        return self._button_map.get(button_id)

    def hit_test(self, point: tuple[int, int] | None) -> str | None:
        """Retorna o id do botão sob `point`, ou None."""
        if point is None:
            return None
        for btn in self.buttons:
            if btn.contains(point):
                return btn.id
        return None

    def draw(self, frame: np.ndarray, state: HudState) -> None:
        """Desenha barra superior semitransparente, botões, estado e toast."""
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (0, 0),
            (frame.shape[1], self.toolbar_height),
            (24, 24, 28),
            -1,
        )
        cv2.addWeighted(
            overlay,
            config.TOOLBAR_ALPHA,
            frame,
            1.0 - config.TOOLBAR_ALPHA,
            0,
            frame,
        )
        cv2.line(
            frame,
            (0, self.toolbar_height),
            (frame.shape[1], self.toolbar_height),
            (72, 72, 82),
            1,
        )

        for btn in self.buttons:
            self._draw_button(frame, btn, state)

        self._draw_status_badge(frame, state)
        if state.toast_message:
            self._draw_toast(frame, state.toast_message)

    def _draw_button(self, frame: np.ndarray, btn: ButtonSpec, state: HudState) -> None:
        """Renderiza um botão individual da barra superior."""
        is_hovered = state.hovered_button == btn.id
        is_active = (
            (btn.kind == "color" and not state.eraser_active and btn.color_bgr == state.active_color_bgr)
            or (btn.kind == "thickness" and btn.thickness_px == state.active_thickness_px)
            or (btn.id == config.ACTION_ERASER and state.eraser_active)
        )

        if btn.kind == "color" and btn.color_bgr is not None:
            cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), btn.color_bgr, -1)
        else:
            bg = (52, 54, 64)
            if is_active:
                bg = (78, 92, 122)
            elif btn.id == config.ACTION_CLEAR and is_hovered:
                bg = (68, 52, 118)
            cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), bg, -1)

        border_color = (255, 255, 255) if (is_active or is_hovered) else (110, 110, 124)
        border_w = 3 if is_active else (2 if is_hovered else 1)
        cv2.rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), border_color, border_w)

        if is_hovered and state.dwell_progress > 0.0 and not state.cooldown_active:
            bar_w = int((btn.x2 - btn.x1) * min(1.0, state.dwell_progress))
            bar_color = (80, 140, 255) if btn.id == config.ACTION_CLEAR else (120, 235, 160)
            cv2.rectangle(
                frame,
                (btn.x1, btn.y2 - 5),
                (btn.x1 + bar_w, btn.y2),
                bar_color,
                -1,
            )

        cx = (btn.x1 + btn.x2) // 2
        cy = (btn.y1 + btn.y2) // 2

        if btn.kind == "thickness" and btn.thickness_px is not None:
            radius = max(3, min(14, btn.thickness_px + 1))
            cv2.circle(frame, (cx, cy - 6), radius, (240, 240, 245), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                btn.label,
                (cx - 6, btn.y2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (225, 225, 230),
                1,
                cv2.LINE_AA,
            )
        elif btn.kind == "action":
            font_scale = 0.50
            (tw, th), _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            tx = cx - tw // 2
            ty = cy + th // 2
            text_color = (245, 245, 250)
            cv2.putText(
                frame,
                btn.label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                1,
                cv2.LINE_AA,
            )

    def _draw_status_badge(self, frame: np.ndarray, state: HudState) -> None:
        """Exibe o estado atual do gesto no canto inferior esquerdo."""
        mode_colors = {
            GestureMode.DRAW: (90, 220, 120),
            GestureMode.MOVE: (255, 200, 90),
            GestureMode.ERASE: (100, 110, 255),
            GestureMode.SELECT: (80, 220, 255),
            GestureMode.IDLE: (160, 160, 175),
        }
        label = state.mode.value
        if state.mode == GestureMode.DRAW and state.eraser_active:
            label = "DRAW (BORRACHA)"
        if state.cooldown_active:
            label = f"{label} · COOLDOWN"

        h = frame.shape[0]
        x1, y1 = 18, h - 52
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        x2, y2 = x1 + tw + 28, h - 16

        cv2.rectangle(frame, (x1, y1), (x2, y2), (24, 24, 28), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), mode_colors[state.mode], 2)
        cv2.putText(
            frame,
            label,
            (x1 + 14, y2 - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (245, 245, 250),
            2,
            cv2.LINE_AA,
        )

    def _draw_toast(self, frame: np.ndarray, message: str) -> None:
        """Exibe feedback temporário de ação concluída."""
        h, w = frame.shape[:2]
        font_scale = 0.6
        (tw, th), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cx = w // 2
        x1 = cx - tw // 2 - 18
        x2 = cx + tw // 2 + 18
        y2 = h - 18
        y1 = y2 - th - 20

        cv2.rectangle(frame, (x1, y1), (x2, y2), (28, 32, 38), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 235, 160), 2)
        cv2.putText(
            frame,
            message,
            (x1 + 18, y2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (245, 245, 250),
            2,
            cv2.LINE_AA,
        )

    def draw_cursor(
        self,
        frame: np.ndarray,
        point: tuple[int, int],
        mode: GestureMode,
        active_color_bgr: tuple[int, int, int],
        dwell_progress: float = 0.0,
        eraser_radius: int = config.ERASER_RADIUS_PX,
        eraser_active: bool = False,
        cooldown_active: bool = False,
    ) -> None:
        """Renderiza o cursor com cor ativa e anel de progresso do dwell."""
        if mode == GestureMode.ERASE or (mode == GestureMode.DRAW and eraser_active):
            cv2.circle(frame, point, eraser_radius, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, point, 4, (90, 100, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, point, 10, active_color_bgr, -1, cv2.LINE_AA)
            cv2.circle(frame, point, 11, (20, 20, 24), 2, cv2.LINE_AA)

        if dwell_progress > 0.0 and not cooldown_active:
            angle = int(360 * min(1.0, dwell_progress))
            cv2.ellipse(
                frame,
                point,
                (22, 22),
                -90,
                0,
                angle,
                (120, 235, 160),
                4,
                cv2.LINE_AA,
            )
