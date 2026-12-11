"""
vision_core.py - núcleo de visão do pacote (NÃO depende de ROS).

Reúne tudo o que foi validado no script de vídeo: mapeamento de classes,
detector RF-DETR, segmentação clássica (HSV) e geometria de distância.
Os nós ROS 2 apenas chamam estas funções, então o que funciona no vídeo
é exatamente o que roda no ROS.
"""
import math

import cv2
import numpy as np

# ------------------------------------------------------------------ constantes
# IDs do checkpoint do Roboflow (confirmados no diagnóstico): vão de 1 a 4.
ID2NAME = {1: "ball", 2: "crossbar", 3: "line", 4: "robot"}

# Limiar de confiança por classe (ajuste olhando o resultado).
LIMIARES = {"ball": 0.40, "crossbar": 0.50, "robot": 0.50, "line": 0.60}

CORES = {  # BGR
    "ball": (0, 165, 255),
    "crossbar": (255, 200, 0),
    "line": (255, 0, 255),
    "robot": (0, 0, 255),
}

# HSV (OpenCV: H 0-179, S 0-255, V 0-255). Ajuste com seus frames/simulação.
VERDE_LO, VERDE_HI = (30, 40, 40), (90, 255, 255)
BRANCO_LO, BRANCO_HI = (0, 0, 170), (179, 70, 255)


# ------------------------------------------- sensor_msgs/Image <-> numpy (sem cv_bridge)
# O cv_bridge do apt é compilado com NumPy 1.x e costuma quebrar quando o pip
# instala NumPy 2.x (o seu caso, por causa do torch). Converter na mão evita isso.
_CANAIS = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}


def imgmsg_to_bgr(msg):
    """sensor_msgs/Image -> array BGR (H, W, 3) do OpenCV."""
    enc = msg.encoding.lower()
    if enc not in _CANAIS:
        raise ValueError(f"Encoding de imagem não suportado: {msg.encoding}")
    c = _CANAIS[enc]
    try:                                  # bytes, array.array e ndarray (buffer protocol)
        buf = np.frombuffer(msg.data, dtype=np.uint8)
    except (TypeError, ValueError):       # lista de ints
        buf = np.asarray(msg.data, dtype=np.uint8)
    img = buf.reshape(msg.height, msg.step)[:, : msg.width * c]  # descarta padding
    img = np.ascontiguousarray(img.reshape(msg.height, msg.width, c))
    if enc == "bgr8":
        return img.copy()
    conv = {"rgb8": cv2.COLOR_RGB2BGR, "bgra8": cv2.COLOR_BGRA2BGR,
            "rgba8": cv2.COLOR_RGBA2BGR, "mono8": cv2.COLOR_GRAY2BGR}[enc]
    return cv2.cvtColor(img, conv)


def preencher_imgmsg(msg, frame, encoding="bgr8"):
    """Preenche um sensor_msgs/Image com um array do OpenCV (cabeçalho é com você)."""
    frame = np.ascontiguousarray(frame)
    canais = 1 if frame.ndim == 2 else frame.shape[2]
    msg.height, msg.width = int(frame.shape[0]), int(frame.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = msg.width * canais
    msg.data = frame.tobytes()
    return msg


def set_bbox_center(bbox, cx, cy):
    """vision_msgs 4.x usa center.position.x; versões antigas usam center.x."""
    try:
        bbox.center.position.x = float(cx)
        bbox.center.position.y = float(cy)
    except AttributeError:
        bbox.center.x = float(cx)
        bbox.center.y = float(cy)


def get_bbox_center(bbox):
    try:
        return bbox.center.position.x, bbox.center.position.y
    except AttributeError:
        return bbox.center.x, bbox.center.y


# ------------------------------------------------------------------- detecção
class Detector:
    """Envolve o RF-DETR. Sem pesos, devolve lista vazia (útil para testar o resto)."""

    def __init__(self, pesos=None, limiar=None):
        self.limiares = dict(LIMIARES)
        if limiar is not None:               # um único limiar para todas as classes
            self.limiares = {k: limiar for k in self.limiares}
        self.model = None
        if pesos:
            from rfdetr import RFDETRSmall   # import tardio: só quando há pesos
            self.model = RFDETRSmall(pretrain_weights=pesos, num_classes=4)
            try:
                self.model.optimize_for_inference()
            except Exception:
                pass

    def __call__(self, frame_bgr):
        """-> lista de (classe, confiança, (x1, y1, x2, y2))."""
        if self.model is None:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det = self.model.predict(rgb, threshold=min(self.limiares.values()))
        if det is None or len(det) == 0:
            return []
        saida = []
        for xyxy, cid, conf in zip(det.xyxy, det.class_id, det.confidence):
            nome = ID2NAME.get(int(cid))
            if nome is None or conf < self.limiares[nome]:
                continue
            saida.append((nome, float(conf), tuple(float(v) for v in xyxy)))
        return saida


# ---------------------------------------------------------------- segmentação
def _kernel(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def mascara_campo(frame):
    """Região do campo = grama verde com os buracos (linhas, bola, robôs) preenchidos.
    Serve para ignorar arquibancada/plateia, que gera falsos positivos no branco."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grama = cv2.inRange(hsv, VERDE_LO, VERDE_HI)
    grama = cv2.morphologyEx(grama, cv2.MORPH_OPEN, _kernel(5))
    campo = cv2.morphologyEx(grama, cv2.MORPH_CLOSE, _kernel(41))
    cont, _ = cv2.findContours(campo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regiao = np.zeros(frame.shape[:2], np.uint8)
    if cont:
        cv2.drawContours(regiao, [max(cont, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return regiao


def segmentar_linhas(frame, regiao_campo):
    """Linhas = branco dentro do campo, limpo por morfologia, só componentes alongados."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    branco = cv2.inRange(hsv, BRANCO_LO, BRANCO_HI)
    interior = cv2.erode(regiao_campo, _kernel(9))
    mask = cv2.bitwise_and(branco, interior)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(7))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    limpo = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 150:
            continue
        pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        maior, menor = max(rw, rh), max(1.0, min(rw, rh))
        if maior >= 50 and maior / menor >= 3.0:    # linha = comprida e fina
            limpo[lab == i] = 255
    return limpo


def retas_hough(mask_linhas, min_len=60, gap=15):
    retas = cv2.HoughLinesP(mask_linhas, 1, np.pi / 180, threshold=50,
                            minLineLength=min_len, maxLineGap=gap)
    if retas is None:
        return []
    return [tuple(int(v) for v in r) for r in np.asarray(retas).reshape(-1, 4)]


def segmentar_na_caixa(frame, caixa, classe):
    """Máscara (tamanho do frame) do objeto dentro da caixa detectada.
    ball/robot: tudo que não é grama; crossbar: pixels brancos."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in caixa]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    saida = np.zeros((h, w), np.uint8)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return saida

    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    if classe == "crossbar":
        m = cv2.inRange(hsv, BRANCO_LO, BRANCO_HI)
    else:
        m = cv2.bitwise_not(cv2.inRange(hsv, VERDE_LO, VERDE_HI))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _kernel(3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kernel(5))

    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cont:
        return saida
    maior = max(cont, key=cv2.contourArea)
    if cv2.contourArea(maior) < 0.1 * m.size:      # máscara minúscula: usa a caixa
        saida[y1:y2, x1:x2] = 255
        return saida
    parcial = np.zeros_like(m)
    cv2.drawContours(parcial, [maior], -1, 255, cv2.FILLED)
    saida[y1:y2, x1:x2] = parcial
    return saida


def segmentar_frame(frame, deteccoes):
    """Segmentação completa de um quadro.
    Retorna (mask_linhas, retas, deteccoes_objetos, mascaras_objetos).
    As detecções de 'line' do modelo são ignoradas: linhas vêm do HSV."""
    regiao = mascara_campo(frame)
    mask_linhas = segmentar_linhas(frame, regiao)

    objetos = [d for d in deteccoes if d[0] != "line"]
    for nome, _, (x1, y1, x2, y2) in objetos:     # bola/robô não são linha
        if nome in ("ball", "robot"):
            mask_linhas[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 0
    retas = retas_hough(mask_linhas)
    mascaras = [segmentar_na_caixa(frame, caixa, nome) for nome, _, caixa in objetos]
    return mask_linhas, retas, objetos, mascaras


# ---------------------------------------------------------------- visualização
def _sobrepor(img, mask, cor, alpha=0.45):
    if mask is None or not mask.any():
        return
    camada = np.zeros_like(img)
    camada[:] = cor
    m = mask > 0
    img[m] = cv2.addWeighted(img, 1 - alpha, camada, alpha, 0)[m]


def desenhar(frame, mask_linhas, retas, objetos, mascaras, fps=None):
    out = frame.copy()
    _sobrepor(out, mask_linhas, CORES["line"])
    for x1, y1, x2, y2 in retas:
        cv2.line(out, (x1, y1), (x2, y2), (0, 255, 0), 1)
    for (nome, _, _), m in zip(objetos, mascaras):
        _sobrepor(out, m, CORES.get(nome, (255, 255, 255)))
    for nome, conf, (x1, y1, x2, y2) in objetos:
        cor = CORES.get(nome, (255, 255, 255))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, cor, 2)
        cv2.putText(out, f"{nome} {conf:.0%}", (p1[0], max(15, p1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 2, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(out, f"{fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------- geometria
def focal_de_fov(largura_px, hfov_deg):
    """Distância focal em pixels a partir do campo de visão horizontal."""
    return (largura_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def dist_por_tamanho(f_px, tamanho_real_m, tamanho_px):
    """Modelo pinhole: Z = f * tamanho_real / tamanho_na_imagem (profundidade)."""
    if tamanho_px is None or tamanho_px <= 0:
        return None
    return f_px * tamanho_real_m / tamanho_px


def dist_por_chao(v_base, fy, cy, altura_cam_m, pitch_deg):
    """Distância horizontal até o ponto de contato com o chão (borda inferior da caixa).
    pitch_deg > 0 = câmera inclinada para baixo. Exige altura da câmera conhecida."""
    ang = math.atan2(v_base - cy, fy) + math.radians(pitch_deg)
    if altura_cam_m <= 0 or ang <= 0.01:      # acima do horizonte: sem solução
        return None
    return altura_cam_m / math.tan(ang)


def azimute_deg(u, fx, cx):
    """Ângulo horizontal do objeto (positivo = direita do eixo da câmera)."""
    return math.degrees(math.atan2(u - cx, fx))
