#!/usr/bin/env python3
"""
Etapa C - Pipeline: aquisição -> detecção -> segmentação (futebol de robôs).

Exemplos:
    # só segmentação clássica (sem modelo), útil para ajustar o HSV
    python pipeline.py --source video_teste.mp4 --output saida.mp4

    # com o RF-DETR treinado
    python pipeline.py --source video_teste.mp4 --weights models/rfdetr_small/weights.pt \
        --threshold 0.47 --output saida.mp4

    # Video de exemplo disponivel no drive: saida.mp4

    # webcam / pasta de imagens
    python pipeline.py --source 0 --weights ... --show
    python pipeline.py --source test_images/ --weights ...

Dependências: opencv-python, numpy e (para detecção) rfdetr + supervision.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

# IDs do checkpoint do Roboflow (confirmados no diagnóstico): vão de 1 a 4.
ID2NAME = {1: "ball", 2: "crossbar", 3: "line", 4: "robot"}

# Limiar de confiança por classe (ajuste olhando o vídeo).
LIMIARES = {"ball": 0.40, "crossbar": 0.50, "robot": 0.50, "line": 0.60}

CORES = {  # BGR
    "ball": (0, 165, 255),
    "crossbar": (255, 200, 0),
    "line": (255, 0, 255),
    "robot": (0, 0, 255),
}

# ---------------------------------------------------------------- parâmetros HSV
# Ajuste com seus frames. OpenCV: H 0-179, S 0-255, V 0-255.
VERDE_LO = (30, 40, 40)
VERDE_HI = (90, 255, 255)
BRANCO_LO = (0, 0, 170)       # baixa saturação, alto brilho
BRANCO_HI = (179, 70, 255)


# ================================================================ 1. AQUISIÇÃO
def adquirir(fonte):
    """Gera frames BGR de webcam (int), vídeo (arquivo) ou pasta de imagens."""
    if os.path.isdir(fonte):
        arquivos = sorted(
            f for ext in ("*.jpg", "*.jpeg", "*.png")
            for f in glob.glob(os.path.join(fonte, ext))
        )
        for caminho in arquivos:
            img = cv2.imread(caminho)
            if img is not None:
                yield img
        return

    cap = cv2.VideoCapture(int(fonte) if str(fonte).isdigit() else fonte)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a fonte: {fonte}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


# ================================================================= 2. DETECÇÃO
class Detector:
    """Envolve o RF-DETR. Sem pesos, devolve lista vazia (modo só-segmentação)."""

    def __init__(self, pesos=None, limiar=None):
        self.limiares = dict(LIMIARES)
        if limiar is not None:           # --threshold força o mesmo limiar p/ todas
            self.limiares = {k: limiar for k in self.limiares}
        self.model = None
        if pesos:
            from rfdetr import RFDETRSmall  # import tardio: opcional
            self.model = RFDETRSmall(pretrain_weights=pesos, num_classes=4)
            try:
                self.model.optimize_for_inference()  # se a versão suportar
            except Exception:
                pass

    def __call__(self, frame_bgr):
        """Retorna lista de (classe:str, confiança:float, (x1,y1,x2,y2))."""
        if self.model is None:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # limiar mínimo no modelo; o filtro fino é feito por classe abaixo
        det = self.model.predict(rgb, threshold=min(self.limiares.values()))
        saida = []
        for xyxy, c, s in zip(det.xyxy, det.class_id, det.confidence):
            nome = ID2NAME.get(int(c))
            if nome is None or s < self.limiares[nome]:
                continue
            saida.append((nome, float(s), tuple(float(v) for v in xyxy)))
        return saida


# =============================================================== 3. SEGMENTAÇÃO
def _kernel(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def mascara_campo(frame):
    """Região do campo = grama verde com os buracos (linhas) preenchidos.
    Exclui arquibancada/plateia, que gera falsos positivos no branco."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grama = cv2.inRange(hsv, VERDE_LO, VERDE_HI)
    grama = cv2.morphologyEx(grama, cv2.MORPH_OPEN, _kernel(5))
    # fecha buracos grandes (linhas, bola, robôs) para obter a região do campo
    campo = cv2.morphologyEx(grama, cv2.MORPH_CLOSE, _kernel(41))
    contornos, _ = cv2.findContours(campo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return np.zeros(frame.shape[:2], np.uint8), grama
    maior = max(contornos, key=cv2.contourArea)
    regiao = np.zeros(frame.shape[:2], np.uint8)
    cv2.drawContours(regiao, [maior], -1, 255, cv2.FILLED)
    return regiao, grama


def segmentar_linhas(frame, regiao_campo):
    """Linhas = pixels brancos dentro do campo, limpos por morfologia."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    branco = cv2.inRange(hsv, BRANCO_LO, BRANCO_HI)
    # erode um pouco a região para não pegar a borda (trave, rodapé, plateia)
    interior = cv2.erode(regiao_campo, _kernel(9))
    mask = cv2.bitwise_and(branco, interior)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(7))
    # mantém só componentes alongados (linhas); bola e robô são compactos
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    limpo = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 150:
            continue
        pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        lado_maior, lado_menor = max(rw, rh), max(1.0, min(rw, rh))
        if lado_maior >= 50 and lado_maior / lado_menor >= 3.0:
            limpo[lab == i] = 255
    return limpo


def retas_hough(mask_linhas, min_len=60, gap=15):
    """Extrai segmentos de reta das linhas segmentadas."""
    retas = cv2.HoughLinesP(mask_linhas, 1, np.pi / 180, threshold=50,
                            minLineLength=min_len, maxLineGap=gap)
    if retas is None:
        return []
    # formato (N,1,4) ou (N,4) conforme a versão do OpenCV
    return [tuple(int(v) for v in r) for r in np.asarray(retas).reshape(-1, 4)]


def segmentar_na_caixa(frame, caixa, classe):
    """Máscara (do tamanho do frame) do objeto dentro da caixa detectada.
    - ball/robot: tudo que não é grama dentro da caixa (maior componente)
    - crossbar: pixels brancos dentro da caixa
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in caixa]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    saida = np.zeros((h, w), np.uint8)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return saida

    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    if classe == "crossbar":
        m = cv2.inRange(hsv, BRANCO_LO, BRANCO_HI)
    else:
        grama = cv2.inRange(hsv, VERDE_LO, VERDE_HI)
        m = cv2.bitwise_not(grama)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _kernel(3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kernel(5))

    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cont:
        return saida
    maior = max(cont, key=cv2.contourArea)
    if cv2.contourArea(maior) < 0.1 * m.size:   # máscara minúscula: usa a caixa
        saida[y1:y2, x1:x2] = 255
        return saida
    parcial = np.zeros_like(m)
    cv2.drawContours(parcial, [maior], -1, 255, cv2.FILLED)
    saida[y1:y2, x1:x2] = parcial
    return saida


# ============================================================== 4. VISUALIZAÇÃO
def _sobrepor(img, mask, cor, alpha=0.45):
    if mask is None or not mask.any():
        return
    cor_img = np.zeros_like(img)
    cor_img[:] = cor
    m = mask > 0
    img[m] = cv2.addWeighted(img, 1 - alpha, cor_img, alpha, 0)[m]


def desenhar(frame, mask_linhas, retas, deteccoes, mascaras_obj, fps):
    out = frame.copy()
    _sobrepor(out, mask_linhas, CORES["line"])
    for x1, y1, x2, y2 in retas:
        cv2.line(out, (x1, y1), (x2, y2), (0, 255, 0), 1)
    for (nome, _, _), m in zip(deteccoes, mascaras_obj):
        _sobrepor(out, m, CORES.get(nome, (255, 255, 255)))
    for nome, conf, (x1, y1, x2, y2) in deteccoes:
        cor = CORES.get(nome, (255, 255, 255))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, cor, 2)
        cv2.putText(out, f"{nome} {conf:.2f}", (p1[0], max(15, p1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 2, cv2.LINE_AA)
    cv2.putText(out, f"{fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# =================================================================== 5. PIPELINE
def processar(frame, detector):
    """Um quadro completo. Retorna (mask_linhas, retas, deteccoes, mascaras_obj)."""
    regiao, _ = mascara_campo(frame)
    mask_linhas = segmentar_linhas(frame, regiao)

    deteccoes = [d for d in detector(frame) if d[0] != "line"]  # linhas: via HSV
    # bola/robô detectados não são linha: tira as caixas deles da máscara de linhas
    for nome, _, (x1, y1, x2, y2) in deteccoes:
        if nome in ("ball", "robot"):
            mask_linhas[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 0
    retas = retas_hough(mask_linhas)
    mascaras = [segmentar_na_caixa(frame, caixa, nome) for nome, _, caixa in deteccoes]
    return mask_linhas, retas, deteccoes, mascaras


def main():
    ap = argparse.ArgumentParser(description="Pipeline Etapa C (EDROM Visão)")
    ap.add_argument("--source", required=True, help="0 (webcam), vídeo ou pasta")
    ap.add_argument("--weights", default=None, help="pesos do RF-DETR (opcional)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="limiar único p/ todas as classes (padrão: LIMIARES por classe)")
    ap.add_argument("--output", default=None, help="vídeo de saída (.mp4)")
    ap.add_argument("--show", action="store_true", help="mostra janela (q sai)")
    ap.add_argument("--skip", type=int, default=0,
                    help="processa 1 a cada N+1 quadros (aumenta FPS)")
    args = ap.parse_args()

    detector = Detector(args.weights, args.threshold)
    writer = None
    fps_suave, t_ant, n = 0.0, time.time(), 0

    for i, frame in enumerate(adquirir(args.source)):
        if args.skip and i % (args.skip + 1):
            continue
        t0 = time.time()
        mask_l, retas, dets, masks = processar(frame, detector)
        dt = time.time() - t0
        fps_inst = 1.0 / dt if dt > 0 else 0.0
        fps_suave = fps_inst if n == 0 else 0.9 * fps_suave + 0.1 * fps_inst
        n += 1

        vis = desenhar(frame, mask_l, retas, dets, masks, fps_suave)

        if args.output:
            if writer is None:
                h, w = vis.shape[:2]
                # com --skip N só 1 a cada N+1 quadros é gravado: reduz o FPS de saída
                # para o vídeo não ficar acelerado (assume fonte de ~30 FPS)
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                         30.0 / (args.skip + 1), (w, h))
            writer.write(vis)
        if args.show:
            cv2.imshow("pipeline", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"{n} quadros processados | FPS médio (pipeline): {fps_suave:.1f}")


if __name__ == "__main__":
    main()
