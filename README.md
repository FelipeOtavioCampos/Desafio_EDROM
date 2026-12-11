# Desafio Técnico EDROM — Visão

**Autor:** Felipe Otávio de Campos — Engenharia de Controle e Automação, UFU

Projeto do processo seletivo da EDROM (área de Visão): detectar os objetos do futebol de
robôs (**bola, trave, linhas do campo e robô**) com uma rede neural, segmentá-los e medir a
distância até eles dentro de uma simulação com ROS 2.

O relatório completo (com as explicações e os resultados) está em `relatorio/`.
Aqui fica o essencial: o que existe, como instalar e como rodar.

---

## Situação de cada etapa (sem enfeite)

| Etapa | O que era pedido | Situação |
|---|---|---|
| **A** | Dataset de detecção | **Feita.** 158 imagens, 4 classes, anotadas no Roboflow |
| **B** | Fine-tuning de um modelo | **Feita.** RF-DETR Small (e comparação com YOLO26 Small) |
| **C** | Pipeline: aquisição, detecção e segmentação | **Feita**, como nós do ROS 2 (`edrom_visao`), testada com um vídeo real. O script `pipeline.py` tem a mesma lógica, mas não o usei nos testes com o modelo |
| **D** | Simulação interativa + distância com ROS 2 | **Parcial.** A simulação roda e mede a distância da bola, mas o modelo **não reconheceu o robô simulado** e não há vídeo de demonstração (veja *Limitações*) |

---

## Estrutura sugerida do repositório

```
edrom-visao/
├── README.md
├── relatorio/                      # relatório em PDF
├── scripts/
│   ├── identificacao_rfdetr.py     # só detecção: modelo rodando num vídeo (o que usei para testar o modelo)
│   ├── pipeline.py                 # versão em um script do pipeline (detecção + segmentação HSV)
│   └── avaliar_distancia.py        # mede o erro da distância na simulação
├── resultados/
│   └── avaliacao_distancia.csv     # tabela de erro de distância
└── ros2_ws/src/edrom_visao/        # pacote ROS 2 (nós, launch files e mundo do Gazebo)
    ├── edrom_visao/                # código Python dos nós
    ├── launch/                     # video_pipeline.launch.py e sim.launch.py
    └── worlds/campo_edrom.sdf      # mundo do Gazebo
```

O **dataset** (exportado em formato COCO) e os **pesos** do modelo (`weights.pt`, 127 MB)
são grandes para ficar no repositório. Os links estão no e-mail de entrega. Coloque o
`weights.pt` em uma pasta `models/` e ajuste os caminhos nos comandos abaixo.

---

## Requisitos

Testado em **Linux Mint 22** (base Ubuntu 24.04), com **ROS 2 Jazzy**, **Gazebo Harmonic**
e **Python 3.12**. Funciona só com CPU (a inferência é lenta, mas roda).

```bash
# ROS 2 Jazzy: siga o guia oficial (docs.ros.org > Installation > Jazzy > Ubuntu deb packages)
sudo apt install ros-jazzy-desktop ros-dev-tools
sudo apt install ros-jazzy-ros-gz ros-jazzy-vision-msgs ros-jazzy-message-filters \
                 ros-jazzy-rqt-image-view ros-jazzy-teleop-twist-keyboard ffmpeg
```

### Ambiente Python

Crie o ambiente virtual **em um caminho sem espaços** (importante, veja *Problemas comuns*) e
com acesso aos pacotes do ROS:

```bash
python3 -m venv --system-site-packages ~/venv_ros
source ~/venv_ros/bin/activate
pip install rfdetr supervision opencv-python
pip install "setuptools<80"        # o colcon exige uma versão mais antiga
```

---

## Como rodar

### 1. Só o modelo, num vídeo (o jeito mais simples)

Edite as três variáveis do topo de `scripts/identificacao_rfdetr.py` (`VIDEO_INPUT`,
`VIDEO_OUTPUT`, `MODEL_PATH`) e rode:

```bash
python3 scripts/identificacao_rfdetr.py
```

Desenha as caixas com nome e confiança. No final, converte o vídeo para H.264 com `ffmpeg`
(esse formato abre em celulares e no WhatsApp). Aperte **ESC** para parar antes do fim.

### 2. Pipeline completo em um script (detecção + segmentação)

> **Observação:** este script usa a mesma lógica dos nós do ROS 2 (seção 3), que foi o que usei nos
> meus testes com o modelo. Eu não cheguei a rodar este `pipeline.py` com os pesos; testei apenas a
> parte de segmentação, sem o modelo. Se algo falhar aqui, o caminho testado é o da seção 3.

```bash
python3 scripts/pipeline.py --source video.mp4 --weights models/weights.pt --output saida.mp4
```

`--source` aceita vídeo, webcam (`0`) ou pasta de imagens. Sem `--weights`, roda só a
segmentação clássica (útil para ajustar as cores). `--skip N` processa 1 a cada N+1 quadros.

### 3. Pipeline no ROS 2, com um vídeo no lugar da câmera

Compile o pacote **com o Python do ambiente virtual** (é assim que os nós enxergam o `rfdetr`):

```bash
mkdir -p ~/ros2_ws/src && cp -r ros2_ws/src/edrom_visao ~/ros2_ws/src/
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws
~/venv_ros/bin/python3 -m colcon build --packages-select edrom_visao --symlink-install
source install/setup.bash

ros2 launch edrom_visao video_pipeline.launch.py \
  video_path:=/caminho/video.mp4 weights_path:=/caminho/weights.pt rqt:=true
```

Se a imagem aparecer de cabeça para baixo (vídeos de celular têm um metadado de rotação),
acrescente `rotate_deg:=180` (ou 90 / 270).

### 4. Simulação no Gazebo

```bash
ros2 launch edrom_visao sim.launch.py weights_path:=/caminho/weights.pt rqt:=true
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.2 -p turn:=0.6
```

O segundo comando (em outro terminal) move o robô pelo teclado (`i`, `,`, `j`, `l`, `k`).
O mundo tem um campo de 9×6 m, duas traves, uma bola e um robô com câmera.

### 5. Medir o erro da distância

Com a simulação rodando e o robô **parado** na posição inicial, em outro terminal (sem o
ambiente virtual ativo):

```bash
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
python3 scripts/avaliar_distancia.py --amostras 10 --espera 5
```

O script coloca a bola em 8 posições conhecidas, lê a distância estimada e salva um CSV.

---

## Nós e tópicos do ROS 2

```
Câmera (Gazebo ou vídeo) ──► /camera/image_raw ──► detector_node ──► /detections
                                    │                                    │
                                    └──────────► segmentation_node ◄─────┘
                                                      │
                                                      ├─► /segmentation/image
                                                      └─► /segmentation/lines_mask
/detections + /camera/camera_info ──► distance_node ──► /distances, /ball_distance
```

| Nó | O que faz |
|---|---|
| `video_publisher_node` | Lê um vídeo e o publica como se fosse uma câmera |
| `detector_node` | Roda o RF-DETR e publica as caixas detectadas |
| `segmentation_node` | Segmenta as linhas (HSV) e os objetos dentro das caixas |
| `distance_node` | Estima a distância e o ângulo de cada objeto |

---

## Classes do modelo

| ID | Classe | O que é |
|---|---|---|
| 1 | `ball` | bola |
| 2 | `crossbar` | trave |
| 3 | `line` | linhas do campo |
| 4 | `robot` | robô |

Os IDs começam em **1** (e não em 0): o arquivo COCO exportado pelo Roboflow traz uma categoria 0
chamada `Soccer-Detection` antes das minhas quatro classes. Isso me custou um tempo: o nome das classes não vem dentro do
arquivo de pesos, então o código usa essa tabela para traduzir o número em nome.

---

## Resultados resumidos

**Dataset:** 158 imagens (128 treino, 21 validação, 9 teste), 512×512. São 104 imagens
originais e 54 cópias espelhadas (flip horizontal), só no treino.

**Modelo (conjunto de teste, 9 imagens):**

| Modelo | mAP@50 | Precisão | Recall | F1 |
|---|---|---|---|---|
| **RF-DETR Small** | **97,1%** | 100% | 91,9% | 95,6% |
| YOLO26 Small | 76,3% | 70,0% | 75,8% | 70,6% |

O conjunto de teste é minúsculo (por exemplo, só 1 robô), então esses números são
**indicativos**, não uma garantia.

**Distância na simulação** (bola em 8 posições, de 1 a 4 m):

| Método | Erro médio | Erro relativo |
|---|---|---|
| Pelo chão (borda inferior da caixa) | 0,087 m | 3,8% |
| Pelo tamanho (diâmetro da bola) | 0,371 m | 15,5% |

Os dois métodos subestimam a distância em todas as posições. O erro do ângulo ficou abaixo de 0,2°.

---

## Limitações conhecidas

- **O robô simulado não é reconhecido.** O modelo foi treinado só com fotos reais e a
  simulação gera imagens bem diferentes. A bola é detectada (94% de confiança numa leitura),
  mas o robô não, mesmo com um modelo 3D mais parecido com o real. Não retreinei por falta
  de tempo. O caminho para corrigir: capturar de 30 a 50 imagens da câmera simulada,
  anotá-las, juntá-las ao dataset e treinar de novo.
- **Simulação pouco sólida.** Foi minha primeira vez com Gazebo. O robô desliza com rodas
  escondidas nos pés (não anda de verdade) e o campo é liso, sem textura de grama.
- **Sem vídeo de demonstração.** Meu notebook travava ao rodar Gazebo, detector e
  segmentação juntos, então não consegui gravar a simulação.
- **Dataset pequeno.** Poucos robôs (25 instâncias no total, contando as cópias espelhadas, e só 1 no teste) e o conjunto de teste tem só 9 imagens.
- **Linhas:** o modelo as detecta com caixas, que não servem bem para linhas finas e
  diagonais. Por isso o pipeline usa visão clássica (cor branca em HSV) para as linhas.
- **Cores fixas:** a segmentação por HSV depende da iluminação. Mudando a luz, é preciso
  ajustar as faixas no topo de `vision_core.py`.

---

## Problemas comuns

| Sintoma | Causa e solução |
|---|---|
| `ModuleNotFoundError: rfdetr` ao rodar um nó | O nó usou o Python do sistema. Recompile com `~/venv_ros/bin/python3 -m colcon build ...` |
| O nó nem inicia (erro ao executar o processo) | O ambiente virtual está num caminho **com espaço** (ex.: `Desafio Individual`). O Linux não aceita espaço no interpretador do script. Crie um link sem espaço: `ln -s "/caminho com espaço/.venv" ~/venv_ros` e recompile por ele |
| Imagem de cabeça para baixo | Use `rotate_deg:=180` no launch do vídeo |
| `ros2 topic echo /distances` diz que o tópico não existe | O launch não está rodando (ou outro terminal sem o `source`) |
| Gazebo abre preto ou trava | Tente `LIBGL_ALWAYS_SOFTWARE=1`; se o erro for de renderização, troque `ogre2` por `ogre` em `worlds/campo_edrom.sdf` |
| Vídeo de saída não abre no WhatsApp | O OpenCV grava em um formato antigo. O `identificacao_rfdetr.py` já converte com `ffmpeg` |

---

## Tecnologias

RF-DETR (Roboflow) · YOLO26 (Ultralytics) · Python 3.12 · OpenCV · supervision ·
ROS 2 Jazzy · Gazebo Harmonic · Roboflow (anotação e treino)
