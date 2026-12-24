"""Camada de desenho em NumPy com EMA, undo stack, borracha e exportação PNG."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class Canvas:
    """Gerencia o buffer BGR de pintura, máscara de opacidade e histórico."""

    def __init__(
        self,
        width: int,
        height: int,
        ema_alpha: float = 0.35,
        max_undo: int = 10,
    ) -> None:
        """Inicializa um canvas transparente com as dimensões especificadas."""
        self.width = width
        self.height = height
        self.ema_alpha = ema_alpha
        self.max_undo = max_undo

        self._layer = np.zeros((height, width, 3), dtype=np.uint8)
        self._mask = np.zeros((height, width), dtype=np.uint8)
        self._undo_stack: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=max_undo)
        self._last_point: tuple[float, float] | None = None

    def reset_stroke(self) -> None:
        """Encerra o traço atual para evitar linhas ligando pontos distantes."""
        self._last_point = None

    def apply_ema(self, point: tuple[int, int]) -> tuple[int, int]:
        """Aplica suavização exponencial (EMA) à posição da ponta do indicador."""
        x, y = float(point[0]), float(point[1])
        if self._last_point is None:
            self._last_point = (x, y)
            return int(round(x)), int(round(y))

        px, py = self._last_point
        sx = self.ema_alpha * x + (1.0 - self.ema_alpha) * px
        sy = self.ema_alpha * y + (1.0 - self.ema_alpha) * py
        self._last_point = (sx, sy)
        return int(round(sx)), int(round(sy))

    def push_undo(self) -> None:
        """Salva um snapshot atual na pilha de desfazer (limite fixo)."""
        self._undo_stack.append((self._layer.copy(), self._mask.copy()))

    def undo(self) -> bool:
        """Restaura o último snapshot salvo; retorna True se houve restauração."""
        if not self._undo_stack:
            return False
        layer, mask = self._undo_stack.pop()
        self._layer = layer
        self._mask = mask
        self.reset_stroke()
        return True

    def draw_to(
        self,
        point: tuple[int, int],
        color_bgr: tuple[int, int, int],
        thickness: int,
    ) -> tuple[int, int]:
        """Desenha um segmento suavizado até `point` e retorna o ponto EMA."""
        prev = (
            (int(round(self._last_point[0])), int(round(self._last_point[1])))
            if self._last_point is not None
            else None
        )
        curr = self.apply_ema(point)
        start = prev if prev is not None else curr

        cv2.line(self._layer, start, curr, color_bgr, thickness, cv2.LINE_AA)
        cv2.line(self._mask, start, curr, 255, thickness, cv2.LINE_AA)
        return curr

    def erase_at(self, point: tuple[int, int], radius: int) -> None:
        """Apaga traços em um círculo centrado em `point`."""
        cv2.circle(self._layer, point, radius, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(self._mask, point, radius, 0, -1, cv2.LINE_AA)

    def clear(self) -> bool:
        """Limpa o canvas, salvando antes no histórico caso haja conteúdo."""
        if not np.any(self._mask):
            self.reset_stroke()
            return False
        self.push_undo()
        self._layer.fill(0)
        self._mask.fill(0)
        self.reset_stroke()
        return True

    def composite(self, frame: np.ndarray) -> np.ndarray:
        """Compõe o desenho sobre o frame da webcam preservando o fundo."""
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            layer = cv2.resize(self._layer, (frame.shape[1], frame.shape[0]))
            mask = cv2.resize(self._mask, (frame.shape[1], frame.shape[0]))
        else:
            layer = self._layer
            mask = self._mask

        output = frame.copy()
        active = mask > 0
        output[active] = layer[active]
        return output

    def save_png(self, output_dir: Path) -> Path:
        """Exporta o desenho atual como PNG com canal alfa em `output_dir`."""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        target = output_dir / f"aircanvas_{timestamp}.png"
        bgra = np.dstack([self._layer, self._mask])
        ok = cv2.imwrite(str(target), bgra)
        if not ok:
            raise OSError(f"Falha ao salvar imagem em {target}")
        return target
