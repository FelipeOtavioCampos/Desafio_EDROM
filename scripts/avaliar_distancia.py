#!/usr/bin/env python3
"""
avaliar_distancia.py - mede o erro da distância estimada pelo distance_node.

Como funciona: coloca a bola em posições conhecidas (via serviço set_pose do Gazebo),
lê o que o distance_node publica em /distances e compara com a distância real,
calculada pela geometria do mundo.

Pré-requisitos:
  * sim.launch.py rodando (Gazebo + detector + distance_node) com o modelo detectando a bola;
  * o robô PARADO na posição inicial do mundo (-1.5, 0), sem ter sido movido pelo teleop.

Uso:
  source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
  python3 avaliar_distancia.py                # padrão: 8 posições, 15 amostras cada
  python3 avaliar_distancia.py --amostras 30 --saida resultado.csv

Saída: tabela no terminal e um CSV para colar no relatório.
"""
import argparse
import csv
import json
import math
import statistics
import subprocess
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# --- geometria do mundo (campo_edrom.sdf): ajuste se você mudar o robô ou a câmera ---
ROBO_X, ROBO_Y = -1.5, 0.0     # posição inicial do robô
CAM_DX = 0.056                 # câmera 5,6 cm à frente do centro do robô
CAM_H = 0.40                   # altura da câmera (m)
PITCH = 0.15                   # inclinação da câmera para baixo (rad)
BOLA_R = 0.07                  # raio da bola (m)

# (distância à frente da câmera em m, deslocamento lateral em m; y > 0 = esquerda)
ALVOS = [(1.0, 0.0), (1.5, 0.0), (2.0, 0.0), (2.5, 0.0), (3.0, 0.0), (4.0, 0.0),
         (2.0, 0.5), (2.0, -0.5)]


def verdade(dx, dy):
    """Distâncias reais da câmera até a bola, no mesmo sentido de cada método.
    - profundidade: projeção no eixo óptico (o que o método "size" estima);
    - à frente: distância horizontal ao longo da direção do robô (método "ground");
    - azimute: positivo à direita do eixo da câmera (convenção do distance_node)."""
    prof = dx * math.cos(PITCH) + (CAM_H - BOLA_R) * math.sin(PITCH)
    azim = -math.degrees(math.atan2(dy, dx))
    return prof, dx, azim


def posicionar_bola(mundo, x, y):
    req = (f'name: "bola", position: {{x: {x:.3f}, y: {y:.3f}, z: {BOLA_R}}}, '
           f'orientation: {{w: 1.0}}')
    cmd = ["gz", "service", "-s", f"/world/{mundo}/set_pose",
           "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
           "--timeout", "3000", "--req", req]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and "true" in r.stdout.lower()


class Coletor(Node):
    def __init__(self):
        super().__init__("avaliador_distancia")
        self.amostras = []
        self.create_subscription(String, "/distances", self.cb, 1)   # só a mais recente

    def cb(self, msg):
        try:
            itens = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        for it in itens:
            if it.get("class") == "ball":
                self.amostras.append((it.get("dist_size_m"), it.get("dist_ground_m"),
                                      it.get("bearing_deg")))
                break


def mediana(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def fmt(v, casas=2):
    return "  --  " if v is None else f"{v:.{casas}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mundo", default="campo_edrom")
    ap.add_argument("--amostras", type=int, default=15)
    ap.add_argument("--espera", type=float, default=4.0, help="s para a bola assentar")
    ap.add_argument("--descartar", type=int, default=3,
                    help="amostras iniciais descartadas após mover a bola")
    ap.add_argument("--timeout", type=float, default=12.0, help="s por posição")
    ap.add_argument("--saida", default="avaliacao_distancia.csv")
    args = ap.parse_args()

    rclpy.init()
    no = Coletor()
    linhas = []
    cab = ["dx_m", "dy_m", "prof_real", "prof_est(size)", "erro_prof_m", "erro_prof_%",
           "frente_real", "frente_est(chao)", "erro_frente_m", "azim_real", "azim_est",
           "amostras"]

    print(f"{'dx':>4} {'dy':>5} | {'real':>5} {'size':>6} {'erro':>6} {'%':>6} | "
          f"{'real':>5} {'chao':>6} {'erro':>6} | {'az.real':>7} {'az.est':>7} | n")
    for dx, dy in ALVOS:
        x, y = ROBO_X + CAM_DX + dx, ROBO_Y + dy
        if not posicionar_bola(args.mundo, x, y):
            print("Falha ao mover a bola (gz service set_pose). O Gazebo está rodando com o mundo "
                  f"'{args.mundo}'? Confira com: gz service -l | grep set_pose")
            break
        time.sleep(args.espera)
        # esvazia mensagens que ficaram na fila durante a espera (são do período anterior)
        t_fim = time.time() + 0.5
        while time.time() < t_fim:
            rclpy.spin_once(no, timeout_sec=0.05)
        no.amostras.clear()
        t0 = time.time()
        alvo = args.amostras + args.descartar
        while len(no.amostras) < alvo and time.time() - t0 < args.timeout:
            rclpy.spin_once(no, timeout_sec=0.2)
        no.amostras = no.amostras[args.descartar:]

        prof, frente, azim = verdade(dx, dy)
        e_size = mediana([a[0] for a in no.amostras])
        e_chao = mediana([a[1] for a in no.amostras])
        e_azim = mediana([a[2] for a in no.amostras])
        err_s = None if e_size is None else e_size - prof
        err_c = None if e_chao is None else e_chao - frente
        pct = None if err_s is None else 100.0 * err_s / prof
        alerta = ""
        if e_azim is not None and abs(e_azim - azim) > 5.0:
            alerta = "  (!) azimute não confere: leitura possivelmente desatualizada"
        print(f"{dx:4.1f} {dy:5.1f} | {prof:5.2f} {fmt(e_size):>6} {fmt(err_s):>6} {fmt(pct, 1):>6} | "
              f"{frente:5.2f} {fmt(e_chao):>6} {fmt(err_c):>6} | {azim:7.1f} {fmt(e_azim, 1):>7} | "
              f"{len(no.amostras)}{alerta}")
        linhas.append([dx, dy, round(prof, 3), e_size, err_s, pct, round(frente, 3), e_chao,
                       err_c, round(azim, 2), e_azim, len(no.amostras)])

    # volta a bola para perto do centro
    posicionar_bola(args.mundo, 0.3, 0.2)
    no.destroy_node()
    rclpy.shutdown()

    erros_s = [abs(l[4]) for l in linhas if l[4] is not None]
    erros_c = [abs(l[8]) for l in linhas if l[8] is not None]
    pcts = [abs(l[5]) for l in linhas if l[5] is not None]
    sem_det = [(l[0], l[1]) for l in linhas if l[11] == 0]
    print()
    if erros_s:
        print(f"Método 'size':   erro absoluto médio {statistics.mean(erros_s):.3f} m "
              f"| erro relativo médio {statistics.mean(pcts):.1f}%")
    if erros_c:
        print(f"Método 'chão':   erro absoluto médio {statistics.mean(erros_c):.3f} m")
    if sem_det:
        print(f"Posições SEM detecção da bola: {sem_det}")

    with open(args.saida, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(linhas)
    print(f"CSV salvo em {args.saida}")


if __name__ == "__main__":
    main()
