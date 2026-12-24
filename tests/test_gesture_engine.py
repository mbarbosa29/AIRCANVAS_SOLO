"""Testes unitários da máquina de estados pura em src/gesture_engine.py."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gesture_engine import FingerState, GestureEngine, GestureMode, classify_gesture


DRAW_POSE = FingerState(thumb=False, index=True, middle=False, ring=False, pinky=False)
MOVE_POSE = FingerState(thumb=False, index=True, middle=True, ring=False, pinky=False)
ERASE_POSE = FingerState(thumb=True, index=True, middle=True, ring=True, pinky=True)
FIST_POSE = FingerState()


def test_gesture_engine_has_no_cv2_or_mediapipe_imports() -> None:
    source = (SRC / "gesture_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"cv2", "mediapipe"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden)


def test_classify_gesture_transitions() -> None:
    assert classify_gesture(None) == GestureMode.IDLE
    assert classify_gesture(FIST_POSE) == GestureMode.IDLE
    assert classify_gesture(DRAW_POSE) == GestureMode.DRAW
    assert classify_gesture(MOVE_POSE) == GestureMode.MOVE
    assert classify_gesture(ERASE_POSE) == GestureMode.ERASE


def test_update_returns_base_modes_outside_buttons() -> None:
    engine = GestureEngine()
    assert engine.update(DRAW_POSE, (300, 300), now_ms=0).mode == GestureMode.DRAW
    assert engine.update(MOVE_POSE, (300, 300), now_ms=50).mode == GestureMode.MOVE
    assert engine.update(ERASE_POSE, (300, 300), now_ms=100).mode == GestureMode.ERASE
    assert engine.update(None, None, now_ms=150).mode == GestureMode.IDLE


def test_dwell_triggers_default_button_at_500ms() -> None:
    engine = GestureEngine(dwell_ms_default=500, cooldown_ms=800)

    out0 = engine.update(MOVE_POSE, (50, 30), now_ms=1000, hit_button="color_red")
    assert out0.mode == GestureMode.SELECT
    assert out0.action is None
    assert out0.hovered_button == "color_red"
    assert out0.dwell_progress == 0.0

    out_half = engine.update(MOVE_POSE, (50, 30), now_ms=1250, hit_button="color_red")
    assert out_half.action is None
    assert 0.49 <= out_half.dwell_progress <= 0.51

    out_fire = engine.update(MOVE_POSE, (50, 30), now_ms=1500, hit_button="color_red")
    assert out_fire.mode == GestureMode.SELECT
    assert out_fire.action == "color_red"
    assert out_fire.dwell_progress == 1.0
    assert out_fire.cooldown_active is True


def test_clear_button_requires_1000ms_dwell() -> None:
    engine = GestureEngine(
        dwell_ms_default=500,
        dwell_ms_overrides={"LIMPAR": 1000},
        cooldown_ms=800,
    )

    engine.update(DRAW_POSE, (900, 30), now_ms=0, hit_button="LIMPAR")
    out_500 = engine.update(DRAW_POSE, (900, 30), now_ms=500, hit_button="LIMPAR")
    assert out_500.action is None
    assert 0.49 <= out_500.dwell_progress <= 0.51

    out_999 = engine.update(DRAW_POSE, (900, 30), now_ms=999, hit_button="LIMPAR")
    assert out_999.action is None

    out_1000 = engine.update(DRAW_POSE, (900, 30), now_ms=1000, hit_button="LIMPAR")
    assert out_1000.action == "LIMPAR"
    assert out_1000.cooldown_active is True


def test_cooldown_blocks_trigger_for_800ms() -> None:
    engine = GestureEngine(dwell_ms_default=500, cooldown_ms=800)

    engine.update(MOVE_POSE, (50, 30), now_ms=0, hit_button="SALVAR")
    fired = engine.update(MOVE_POSE, (50, 30), now_ms=500, hit_button="SALVAR")
    assert fired.action == "SALVAR"

    # Cooldown ativo até 1300ms (500 + 800)
    blocked = engine.update(MOVE_POSE, (50, 30), now_ms=1299, hit_button="SALVAR")
    assert blocked.action is None
    assert blocked.cooldown_active is True
    assert blocked.dwell_progress == 0.0

    # Após cooldown, inicia novo dwell do zero
    restarted = engine.update(MOVE_POSE, (50, 30), now_ms=1300, hit_button="SALVAR")
    assert restarted.action is None
    assert restarted.cooldown_active is False
    assert restarted.dwell_progress == 0.0

    refired = engine.update(MOVE_POSE, (50, 30), now_ms=1800, hit_button="SALVAR")
    assert refired.action == "SALVAR"


def test_dwell_resets_when_leaving_or_switching_button() -> None:
    engine = GestureEngine(dwell_ms_default=500, cooldown_ms=800)

    engine.update(DRAW_POSE, (50, 30), now_ms=0, hit_button="DESFAZER")
    out = engine.update(DRAW_POSE, (50, 30), now_ms=400, hit_button="DESFAZER")
    assert out.dwell_progress == 0.8

    # Saiu do botão -> reseta
    left = engine.update(DRAW_POSE, (300, 300), now_ms=450, hit_button=None)
    assert left.dwell_progress == 0.0
    assert left.hovered_button is None

    # Voltou -> começa do zero
    back = engine.update(DRAW_POSE, (50, 30), now_ms=500, hit_button="DESFAZER")
    assert back.action is None
    assert back.dwell_progress == 0.0

    # Trocou diretamente para outro botão -> reinicia contagem
    switched = engine.update(DRAW_POSE, (200, 30), now_ms=900, hit_button="BORRACHA")
    assert switched.action is None
    assert switched.hovered_button == "BORRACHA"
    assert switched.dwell_progress == 0.0

    done = engine.update(DRAW_POSE, (200, 30), now_ms=1400, hit_button="BORRACHA")
    assert done.action == "BORRACHA"
