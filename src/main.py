"""Ponto de entrada do AirCanvas Solo (webcam local + mão direita)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

# Garante imports locais ao executar `python src/main.py` diretamente.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config
from canvas import Canvas
from gesture_engine import GestureEngine, GestureMode
from hand_tracker import HandTracker
from hud import HUD, HudState


def _open_camera() -> cv2.VideoCapture | None:
    """Abre a webcam local e configura a resolução desejada."""
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap


def main() -> int:
    """Inicializa módulos, executa loop principal e encerra de forma limpa."""
    cap = _open_camera()
    if cap is None:
        print(
            f"[AirCanvas Solo] Erro: não foi possível abrir a webcam "
            f"(índice {config.CAMERA_INDEX}). Verifique a conexão e permissões."
        )
        return 1

    try:
        tracker = HandTracker(
            max_num_hands=config.MAX_NUM_HANDS,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            model_path=config.MODEL_PATH,
        )
    except FileNotFoundError as exc:
        cap.release()
        print(f"[AirCanvas Solo] Erro: {exc}")
        return 1

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        tracker.close()
        cap.release()
        print("[AirCanvas Solo] Erro: falha ao ler o primeiro frame da webcam.")
        return 1

    height, width = first_frame.shape[:2]
    canvas = Canvas(
        width=width,
        height=height,
        ema_alpha=config.EMA_ALPHA,
        max_undo=config.MAX_UNDO,
    )
    hud = HUD(frame_width=width, toolbar_height=config.TOOLBAR_HEIGHT)
    engine = GestureEngine(
        dwell_ms_default=config.DWELL_MS_DEFAULT,
        dwell_ms_overrides=hud.dwell_overrides(),
        cooldown_ms=config.COOLDOWN_MS,
    )

    active_color = config.DEFAULT_COLOR_BGR
    active_thickness = config.DEFAULT_THICKNESS_PX
    eraser_active = False
    prev_stroke_mode: GestureMode = GestureMode.IDLE
    toast_message: str | None = None
    toast_until_ms = 0
    start_ns = time.monotonic_ns()

    def set_toast(message: str, now_ms: int) -> None:
        nonlocal toast_message, toast_until_ms
        toast_message = message
        toast_until_ms = now_ms + config.TOAST_DURATION_MS

    def handle_action(action_id: str, now_ms: int) -> None:
        nonlocal active_color, active_thickness, eraser_active
        btn = hud.get_button(action_id)
        if btn is not None and btn.kind == "color" and btn.color_bgr is not None:
            active_color = btn.color_bgr
            eraser_active = False
            set_toast(f"Cor: {btn.label}", now_ms)
        elif btn is not None and btn.kind == "thickness" and btn.thickness_px is not None:
            active_thickness = btn.thickness_px
            set_toast(f"Espessura: {btn.label}", now_ms)
        elif action_id == config.ACTION_ERASER:
            eraser_active = not eraser_active
            status = "ativada" if eraser_active else "desativada"
            set_toast(f"Borracha {status}", now_ms)
        elif action_id == config.ACTION_UNDO:
            if canvas.undo():
                set_toast("Desfeito", now_ms)
            else:
                set_toast("Nada para desfazer", now_ms)
        elif action_id == config.ACTION_CLEAR:
            if canvas.clear():
                set_toast("Canvas limpo", now_ms)
            else:
                set_toast("Canvas já está vazio", now_ms)
        elif action_id == config.ACTION_SAVE:
            try:
                saved = canvas.save_png(config.OUTPUTS_DIR)
                set_toast(f"Salvo: {saved.name}", now_ms)
            except OSError as exc:
                set_toast(f"Erro ao salvar: {exc}", now_ms)

    try:
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                print("[AirCanvas Solo] Aviso: leitura da webcam interrompida.")
                break

            now_ms = int((time.monotonic_ns() - start_ns) // 1_000_000)
            frame = cv2.flip(raw_frame, 1)
            hand = tracker.process(frame, timestamp_ms=now_ms)

            pointer: tuple[int, int] | None = None
            hit_button: str | None = None
            fingers = None

            if hand is not None:
                fingers = hand.fingers
                pointer = hand.index_tip
                hit_button = hud.hit_test(pointer)

            output = engine.update(
                fingers=fingers,
                position=pointer,
                now_ms=now_ms,
                hit_button=hit_button,
            )

            if output.action is not None:
                handle_action(output.action, now_ms)
                canvas.reset_stroke()
                prev_stroke_mode = GestureMode.IDLE
            elif hand is not None and pointer is not None:
                if output.mode == GestureMode.DRAW and pointer[1] > hud.toolbar_height:
                    if prev_stroke_mode != GestureMode.DRAW:
                        canvas.push_undo()
                        canvas.reset_stroke()
                    if eraser_active:
                        canvas.erase_at(pointer, config.ERASER_RADIUS_PX)
                    else:
                        canvas.draw_to(pointer, active_color, active_thickness)
                    prev_stroke_mode = GestureMode.DRAW
                elif output.mode == GestureMode.ERASE and pointer[1] > hud.toolbar_height:
                    if prev_stroke_mode != GestureMode.ERASE:
                        canvas.push_undo()
                    canvas.erase_at(hand.palm_center, config.ERASER_RADIUS_PX)
                    canvas.reset_stroke()
                    prev_stroke_mode = GestureMode.ERASE
                else:
                    canvas.reset_stroke()
                    prev_stroke_mode = GestureMode.IDLE
            else:
                canvas.reset_stroke()
                prev_stroke_mode = GestureMode.IDLE

            composed = canvas.composite(frame)
            active_toast = toast_message if now_ms < toast_until_ms else None
            hud.draw(
                composed,
                HudState(
                    mode=output.mode,
                    active_color_bgr=active_color,
                    active_thickness_px=active_thickness,
                    eraser_active=eraser_active,
                    hovered_button=output.hovered_button,
                    dwell_progress=output.dwell_progress,
                    cooldown_active=output.cooldown_active,
                    toast_message=active_toast,
                ),
            )

            if hand is not None and pointer is not None:
                cursor_point = (
                    hand.palm_center if output.mode == GestureMode.ERASE else pointer
                )
                hud.draw_cursor(
                    composed,
                    cursor_point,
                    mode=output.mode,
                    active_color_bgr=active_color,
                    dwell_progress=output.dwell_progress,
                    eraser_radius=config.ERASER_RADIUS_PX,
                    eraser_active=eraser_active,
                    cooldown_active=output.cooldown_active,
                )

            cv2.imshow(config.WINDOW_NAME, composed)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
