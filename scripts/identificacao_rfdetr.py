import os
import shutil
import subprocess

import cv2
import numpy as np
import supervision as sv
from rfdetr import RFDETRSmall

# ==========================================
# CONFIGURAÇÕES
# ==========================================

VIDEO_INPUT = "video_teste.mp4"
VIDEO_OUTPUT = "video_identificado.mp4"
MODEL_PATH = "./weights.pt"
SHOW_WINDOW = True            # False = não abre janela (mais rápido)
TEMP_OUTPUT = "_temp_sem_conversao.mp4"

# IDs do checkpoint (confirmados no diagnóstico): vão de 1 a 4
ID2NAME = {
    1: "ball",
    2: "crossbar",
    3: "line",
    4: "robot",
}

# Limiar de confiança por classe (ajuste olhando o vídeo de saída)
THRESHOLDS = {
    "ball": 0.80,
    "crossbar": 0.50,
    "line": 0.50,
    "robot": 0.30,
}

# Cor de cada classe (BGR)
COLORS = {
    "ball": sv.Color(0, 165, 255),
    "crossbar": sv.Color(255, 200, 0),
    "line": sv.Color(255, 0, 255),
    "robot": sv.Color(0, 0, 255),
}

# ==========================================
# CARREGAMENTO DO MODELO
# ==========================================

model = RFDETRSmall(pretrain_weights=MODEL_PATH, num_classes=4)

try:
    model.optimize_for_inference()  # acelera a inferência, se a versão suportar
except Exception as e:
    print("optimize_for_inference indisponível:", e)

print("Modelo carregado!")
print("Classes:", ID2NAME)

# ==========================================
# ANOTADORES (uma cor por classe)
# ==========================================

box_annotator = sv.BoxAnnotator(
    color=sv.ColorPalette([COLORS[n] for n in ID2NAME.values()]),
    color_lookup=sv.ColorLookup.CLASS,
)
label_annotator = sv.LabelAnnotator(
    color=sv.ColorPalette([COLORS[n] for n in ID2NAME.values()]),
    color_lookup=sv.ColorLookup.CLASS,
)

# ==========================================
# ABRIR VÍDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_INPUT)

if not cap.isOpened():
    raise RuntimeError("Não foi possível abrir o vídeo.")

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Vídeo: {total_frames} quadros a {fps:.1f} FPS "
      f"(~{total_frames / fps:.0f} s)")

out = None            # criado no 1º quadro, com o tamanho REAL do frame
frames_lidos = 0
frames_gravados = 0
parou_por_esc = False

# ==========================================
# PROCESSAMENTO DOS FRAMES
# ==========================================

min_threshold = min(THRESHOLDS.values())

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break
        frames_lidos += 1

        # Cria o gravador com o tamanho real do frame (evita descarte silencioso)
        if out is None:
            h, w = frame.shape[:2]
            out = cv2.VideoWriter(
                TEMP_OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )
            if not out.isOpened():
                raise RuntimeError("Não foi possível criar o vídeo de saída.")
            print(f"Frame real: {w}x{h}")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        detections = model.predict(frame_rgb, threshold=min_threshold)

        known = np.isin(detections.class_id, list(ID2NAME.keys()))
        detections = detections[known]

        keep = np.array(
            [
                conf >= THRESHOLDS[ID2NAME[int(cid)]]
                for cid, conf in zip(detections.class_id, detections.confidence)
            ],
            dtype=bool,
        )
        detections = detections[keep]

        labels = [
            f"{ID2NAME[int(cid)]} {conf:.0%}"
            for cid, conf in zip(detections.class_id, detections.confidence)
        ]

        draw_det = sv.Detections(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id - 1,   # ID (1-4) -> índice da paleta (0-3)
        )

        annotated_frame = box_annotator.annotate(
            scene=frame.copy(), detections=draw_det
        )
        annotated_frame = label_annotator.annotate(
            scene=annotated_frame, detections=draw_det, labels=labels
        )

        out.write(annotated_frame)
        frames_gravados += 1

        if frames_lidos % 100 == 0:
            print(f"{frames_lidos}/{total_frames} quadros processados")

        if SHOW_WINDOW:
            cv2.imshow("Identificacao RF-DETR", annotated_frame)
            # ESC encerra (se você apertar sem querer, o vídeo fica curto)
            if cv2.waitKey(1) & 0xFF == 27:
                parou_por_esc = True
                break

finally:
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()

print(f"Lidos: {frames_lidos} | Gravados: {frames_gravados} "
      f"| Duração gravada: {frames_gravados / fps:.1f} s")
if parou_por_esc:
    print("AVISO: encerrado com ESC antes do fim do vídeo.")
elif total_frames and frames_lidos < total_frames * 0.98:
    print("AVISO: o vídeo terminou antes do esperado (leitura falhou).")

# ==========================================
# CONVERSÃO PARA H.264 + ÁUDIO (compatível com WhatsApp/celular)
# ==========================================
# O OpenCV grava em MPEG-4 Parte 2 ("mp4v") e sem áudio, formato que
# WhatsApp e muitos celulares não aceitam. O ffmpeg reconverte.

if shutil.which("ffmpeg"):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", TEMP_OUTPUT,          # vídeo anotado (sem áudio)
        "-i", VIDEO_INPUT,          # original (fonte do áudio)
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "24",
        "-pix_fmt", "yuv420p",      # exigido por celulares/WhatsApp
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        "-shortest",
        VIDEO_OUTPUT,
    ]
    subprocess.run(cmd, check=True)
    os.remove(TEMP_OUTPUT)
    print("Vídeo salvo em:", VIDEO_OUTPUT, "(H.264 + AAC)")
else:
    os.replace(TEMP_OUTPUT, VIDEO_OUTPUT)
    print("ffmpeg não encontrado: vídeo salvo em", VIDEO_OUTPUT,
          "(formato mp4v, pode não abrir no WhatsApp).")
    print("Instale com: sudo apt install ffmpeg")
