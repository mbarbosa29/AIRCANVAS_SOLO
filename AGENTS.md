# AGENTS.md — AirCanvas Solo

## Objetivo
Aplicação local em Python + OpenCV + MediaPipe para pintura virtual em tempo real usando exclusivamente a **mão direita** (fluxo 100% monomanual, sem depender de teclado ou segunda mão).

## Restrições de Produto e UX
- **100% mão direita:** nenhuma ação pode exigir atalhos simultâneos ou segunda mão.
- **Processamento 100% local:** nenhum frame ou imagem é enviado para nuvem/API.
- **Histerese e anti-falso-positivo obrigatórios:** toda seleção em botão exige `dwell` temporal (500 ms padrão; 1000 ms para `CLEAR`) + `cooldown` de 800 ms após ação.
- **Feedback visual claro:** exibir cursor com a cor ativa, anel de progresso durante `dwell`, e estado atual (`DRAW`, `MOVE`, `ERASE`, `SELECT`) no HUD.
- **Imagem espelhada:** aplicar `cv2.flip(frame, 1)` antes da detecção para interação intuitiva.

## Stack
- Python 3.10+
- `opencv-python`
- `mediapipe`
- `numpy`
- `pytest` (testes unitários da máquina de estados)

## Arquitetura e Responsabilidades
- `src/config.py`: dataclasses/constantes para resolução, paleta BGR, espessuras, tempos de `dwell`/`cooldown` e fator EMA.
- `src/hand_tracker.py`: encapsula MediaPipe Hands (`max_num_hands=1`, `min_detection_confidence=0.7`, `min_tracking_confidence=0.6`). Retorna lista de 21 landmarks normalizados e convertidos para pixels, além da orientação/dedos estendidos.
- `src/gesture_engine.py`: lógica pura (sem OpenCV/MediaPipe) que recebe estados de dedos + posição `(x, y)` + `now_ms`, e devolve o estado atual (`DRAW`, `MOVE`, `ERASE`, `IDLE`), progresso do `dwell` (`0.0` a `1.0`) e evento disparado (`None` ou ação de botão).
- `src/canvas.py`: gerencia `np.ndarray` do desenho (BGR + lógica de máscara), suavização EMA da ponta do indicador, pilha de `undo` (máximo 10 snapshots), borracha, limpeza e exportação PNG em `outputs/`.
- `src/hud.py`: define retângulos da barra superior (cores, espessuras, `BORRACHA`, `DESFAZER`, `LIMPAR`, `SALVAR`), hit-testing `(x, y)`, renderização semitransparente e anel de progresso no cursor.
- `src/main.py`: inicializa webcam (`cv2.VideoCapture(0)`), orquestra os módulos, compõe canvas + frame + HUD e trata encerramento limpo (`q` / `ESC` / fechamento da janela).
- `tests/test_gesture_engine.py`: testes unitários cobrindo transições `DRAW`/`MOVE`/`ERASE`, disparo por `dwell`, bloqueio por `cooldown` e reset de `dwell` ao sair do botão.

## Regras de Código
- Separe lógica pura (`gesture_engine.py`) de I/O de vídeo (`main.py` / `hand_tracker.py`).
- Type hints em funções públicas e docstrings curtas.
- Não usar variáveis globais mutáveis entre módulos.
- Falha graciosa se a webcam não abrir (mensagem clara no terminal).
- Código, nomes de arquivos e commits prontos para GitHub.