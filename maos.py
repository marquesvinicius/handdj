"""Deteccao de maos (MediaPipe) e extracao de features para a rede neural."""
import os
import sys

# silencia os avisos internos do MediaPipe/TFLite no terminal
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
import numpy as np

_mp_hands = mp.solutions.hands
_mp_draw = mp.solutions.drawing_utils


class DetectorMaos:
    def __init__(self):
        self.hands = _mp_hands.Hands(
            max_num_hands=1,
            model_complexity=1,          # modelo mais preciso (mede igual em FPS: o limite e a camera)
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def processar(self, frame_bgr):
        """Retorna (landmarks, lateralidade) da mao detectada, ou (None, None)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None, None
        lm = res.multi_hand_landmarks[0]
        lado = res.multi_handedness[0].classification[0].label  # "Left"/"Right"
        return lm, lado

    @staticmethod
    def desenhar(frame, lm):
        _mp_draw.draw_landmarks(frame, lm, _mp_hands.HAND_CONNECTIONS)


def features(lm, lado):
    """21 pontos (x, y, z) -> vetor de 63 numeros, invariante a posicao e escala.

    1. Subtrai o pulso (ponto 0): a posicao da mao na tela nao importa.
    2. Espelha a mao esquerda: o mesmo modelo serve para as duas maos.
    3. Divide pela maior distancia: a distancia ate a camera nao importa.
    """
    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
    pts -= pts[0]
    if lado == "Left":
        pts[:, 0] *= -1
    escala = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if escala > 0:
        pts /= escala
    return pts.flatten()


def altura_mao(lm):
    """0.0 = mao embaixo da tela, 1.0 = mao em cima (usa o centro da palma)."""
    y = (lm.landmark[0].y + lm.landmark[9].y) / 2
    return float(np.clip((0.85 - y) / 0.7, 0.0, 1.0))


def abrir_camera(indice):
    """No Windows, DirectShow abre a webcam em <1 s (o padrao MSMF pode travar)."""
    print("Abrindo a webcam...", flush=True)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(indice, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(indice)
    if cap.isOpened():
        # menos atraso: buffer de 1 quadro, MJPG e 30 fps
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Nao consegui abrir a webcam {indice}. Feche outros apps que usam a camera ou mude CAMERA no config.py.")
    print("Webcam aberta. A janela pode abrir atras das outras.", flush=True)
    return cap


def na_borda(lm, margem=0.02):
    """True se algum ponto da mao esta colado na borda (parte da mao provavelmente saiu da imagem)."""
    return any(p.x < margem or p.x > 1 - margem or p.y < margem or p.y > 1 - margem for p in lm.landmark)
