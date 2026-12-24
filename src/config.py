"""Configurações centrais do AirCanvas Solo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ColorOption:
    """Representa uma cor disponível na paleta do HUD."""

    id: str
    name: str
    bgr: tuple[int, int, int]


@dataclass(frozen=True)
class ThicknessOption:
    """Representa uma espessura de traço disponível no HUD."""

    id: str
    label: str
    px: int


# Vídeo / janela
CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720
WINDOW_NAME: str = "AirCanvas Solo"

# Layout do HUD
TOOLBAR_HEIGHT: int = 84
TOOLBAR_ALPHA: float = 0.78

# Paleta BGR
COLOR_OPTIONS: tuple[ColorOption, ...] = (
    ColorOption("color_white", "Branco", (255, 255, 255)),
    ColorOption("color_red", "Vermelho", (59, 59, 255)),
    ColorOption("color_green", "Verde", (94, 214, 94)),
    ColorOption("color_blue", "Azul", (255, 144, 30)),
    ColorOption("color_yellow", "Amarelo", (45, 224, 255)),
    ColorOption("color_purple", "Roxo", (220, 88, 190)),
)

DEFAULT_COLOR_BGR: tuple[int, int, int] = COLOR_OPTIONS[4].bgr

# Espessuras (px)
THICKNESS_OPTIONS: tuple[ThicknessOption, ...] = (
    ThicknessOption("thick_s", "P", 4),
    ThicknessOption("thick_m", "M", 8),
    ThicknessOption("thick_l", "G", 14),
)

DEFAULT_THICKNESS_PX: int = THICKNESS_OPTIONS[1].px
ERASER_RADIUS_PX: int = 36

# Histerese e temporização (ms)
DWELL_MS_DEFAULT: int = 500
DWELL_MS_CLEAR: int = 1000
COOLDOWN_MS: int = 800

# Suavização e histórico
EMA_ALPHA: float = 0.35
MAX_UNDO: int = 10

# MediaPipe Hands
MAX_NUM_HANDS: int = 1
MIN_DETECTION_CONFIDENCE: float = 0.7
MIN_TRACKING_CONFIDENCE: float = 0.6

# Caminhos locais
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
MODEL_PATH: Path = ROOT_DIR / "models" / "hand_landmarker.task"

# Mensagens temporárias (ms)
TOAST_DURATION_MS: int = 2000

# Ações nomeadas da barra superior
ACTION_ERASER: str = "BORRACHA"
ACTION_UNDO: str = "DESFAZER"
ACTION_CLEAR: str = "LIMPAR"
ACTION_SAVE: str = "SALVAR"
