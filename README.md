# AirCanvas Solo

Aplicação local em Python + OpenCV + MediaPipe para pintura virtual em tempo real usando exclusivamente a **mão direita** (webcam espelhada).

## Gestos
- **Indicador levantado:** `DRAW` (desenhar)
- **Indicador + médio levantados:** `MOVE` (mover cursor sem desenhar)
- **Palma aberta (5 dedos):** `ERASE` (borracha)

## Barra superior (seleção por dwell)
- Paleta de cores, espessuras (`P`, `M`, `G`), `BORRACHA`, `DESFAZER`, `LIMPAR`, `SALVAR`
- `dwell` padrão: `500 ms` (`1000 ms` para `LIMPAR`)
- `cooldown` pós-ação: `800 ms`
- Exportação PNG em `outputs/`

## Instalação e execução
```bash
python -m pip install -r requirements.txt
python src/main.py
```

## Testes
```bash
pytest
```

## MediaPipe 1.5+ (Tasks API)
Se a versão instalada do `mediapipe` não possuir `mp.solutions`, coloque o modelo `hand_landmarker.task` em `models/hand_landmarker.task`.

## Atalhos de saída
Pressione `q`, `ESC` ou feche a janela.
