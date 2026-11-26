"""Modo festa: escuta o audio que sai do PC (loopback) e transforma em luz na webcam.

Funciona com QUALQUER fonte (Spotify, modo local, YouTube): captura o que vai para os
alto-falantes, mede o grave e detecta as batidas. Isso alimenta:
  - feixes de luz que balancam e trocam de cor a cada batida
  - a imagem "respirando" no grave
  - pulso de grave em volta da mao
  - rastros de luz nos 5 dedos
  - o DROP: onda de choque, particulas, tremida, flash e aberracao cromatica
"""
import colorsys
import math
import random
import threading
import time
from collections import deque

import cv2
import numpy as np


def _cor(h, s=1.0, v=1.0):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (int(b * 255), int(g * 255), int(r * 255))  # BGR


class OuvidoSistema:
    """Captura o som do sistema (WASAPI loopback) numa thread e analisa em tempo real."""

    def __init__(self):
        self.ok = False
        self._esp = np.zeros(32)
        self.grave = 0.0          # 0..1 relativo a media recente
        self._g_media = 1e-3
        self._batidas, self._lidas, self._t_bat = 0, 0, 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        try:
            import pyaudiowpatch as pa
            p = pa.PyAudio()
            lb = p.get_default_wasapi_loopback()
            sr, ch, n = int(lb["defaultSampleRate"]), lb["maxInputChannels"], 1024
            st = p.open(format=pa.paFloat32, channels=ch, rate=sr, input=True,
                        input_device_index=lb["index"], frames_per_buffer=n)
            self.ok = True
        except Exception as e:
            print("[Festa] sem captura do audio do sistema:", e)
            return
        N = 2048
        freqs = np.fft.rfftfreq(N, 1 / sr)
        janela = np.hanning(N)
        buf = np.zeros(N, np.float32)
        bordas = np.geomspace(30, 16000, 33)
        faixas = [(np.searchsorted(freqs, a), max(np.searchsorted(freqs, b), np.searchsorted(freqs, a) + 1))
                  for a, b in zip(bordas[:-1], bordas[1:])]
        mask_grave = (freqs >= 35) & (freqs <= 140)
        while True:
            try:
                d = np.frombuffer(st.read(n, exception_on_overflow=False), np.float32)
                d = d.reshape(-1, ch).mean(axis=1)
            except Exception:
                time.sleep(0.05)
                continue
            buf = np.concatenate([buf[len(d):], d])
            mag = np.abs(np.fft.rfft(buf * janela))
            e = np.array([mag[a:b].mean() for a, b in faixas])
            self._esp = np.clip(np.log1p(e) / 4.5, 0, 1)
            g = float(mag[mask_grave].mean())
            self._g_media = 0.97 * self._g_media + 0.03 * g
            self.grave = float(np.clip(g / (2.2 * self._g_media + 1e-6), 0, 1))
            agora = time.time()
            # batida = grave bem acima da media recente (e algum som tocando)
            if g > 1.5 * self._g_media and np.sqrt(np.mean(d ** 2)) > 0.01 and agora - self._t_bat > 0.22:
                self._t_bat = agora
                self._batidas += 1

    def espectro(self):
        return self._esp if self.ok else None

    def batida(self):
        """True uma vez por batida detectada."""
        if self._batidas > self._lidas:
            self._lidas = self._batidas
            return True
        return False


class Festa:
    def __init__(self):
        self.dedos = [deque(maxlen=12) for _ in range(5)]
        self.particulas = []
        self.ondas = []
        self.t_drop = -10.0
        self.flash = 0.0
        self.matiz = 0.0
        self.pulso = 0.0
        self._vinheta = None

    def atualizar(self, pontas, palma, batida, drop, golpe=False):
        for i, d in enumerate(self.dedos):
            if pontas:
                d.append(pontas[i])
            elif d:
                d.popleft()
        if batida:
            self.matiz = (self.matiz + 0.13) % 1.0
            self.pulso = 1.0
            if palma:  # o grave "explode" na mao a cada batida
                self.ondas.append([palma[0], palma[1], 30.0, 0.7, _cor(self.matiz), 4])
        if golpe and palma:  # tranco seco: anel + faisca
            self.ondas.append([palma[0], palma[1], 20.0, 1.0, _cor(self.matiz + 0.5), 8])
            for _ in range(30):
                a, v = random.uniform(0, 2 * math.pi), random.uniform(6, 18)
                self.particulas.append([palma[0], palma[1], math.cos(a) * v, math.sin(a) * v, 0.7,
                                        _cor(self.matiz + 0.5)])
        if drop and palma:
            self.t_drop, self.flash = time.time(), 1.0
            for k in range(4):
                self.ondas.append([palma[0], palma[1], 10.0 + k * 30, 1.0, (255, 255, 255), 10])
            for _ in range(160):
                a, v = random.uniform(0, 2 * math.pi), random.uniform(8, 34)
                self.particulas.append([palma[0], palma[1], math.cos(a) * v, math.sin(a) * v, 1.0,
                                        _cor(random.random())])
        self.pulso *= 0.85
        self.flash *= 0.8
        for o in self.ondas:
            o[2] += 22 + 30 * o[3]
            o[3] -= 0.06
        self.ondas = [o for o in self.ondas if o[3] > 0]
        for p in self.particulas:
            p[0] += p[2]; p[1] += p[3]; p[3] += 0.8; p[2] *= 0.95; p[4] -= 0.025
        self.particulas = [p for p in self.particulas if p[4] > 0]

    def _mask_vinheta(self, h, w):
        if self._vinheta is None or self._vinheta.shape[:2] != (h, w):
            y, x = np.ogrid[:h, :w]
            r = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2)
            self._vinheta = np.clip(r - 0.55, 0, 1)[..., None].astype(np.float32)
        return self._vinheta

    def desenhar(self, frame, grave, energia, tensao, qualidade=2):
        """qualidade: 2 = completo | 1 = leve (so rastros, sem feixes/zoom/brilho) | 0 = desligado."""
        if qualidade <= 0:
            return frame
        h, w = frame.shape[:2]
        agora = time.time()
        td = agora - self.t_drop

        # 1) camera "respira" no grave + tremida no drop
        z = (1 + 0.03 * grave + 0.03 * energia if qualidade >= 2 else 1.0) + \
            (0.08 * max(0.0, 1 - td / 0.8) if td < 0.8 else 0)
        dx = dy = 0
        if tensao > 0.05:  # tensao: tremedeira crescente
            dx, dy = random.uniform(-8, 8) * tensao, random.uniform(-8, 8) * tensao
        if td < 0.5:
            forca = 25 * (1 - td / 0.5)
            dx, dy = random.uniform(-forca, forca), random.uniform(-forca, forca)
        if z > 1.002 or dx or dy:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z)
            M[0, 2] += dx
            M[1, 2] += dy
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # 2) ambiente de festa: escurece e acende feixes coloridos
        frame = cv2.convertScaleAbs(frame, alpha=(0.72 if qualidade >= 2 else 0.9) - 0.45 * tensao)
        if qualidade >= 2:
            frame = self._luzes(frame, h, w, agora, grave, energia, tensao)
        return self._camada(frame, h, w, td, grave, energia, tensao, qualidade)

    def _luzes(self, frame, h, w, agora, grave, energia, tensao):
        luz = np.zeros_like(frame)
        for i, x0 in enumerate((0.12, 0.5, 0.88)):
            ang = math.sin(agora * (0.9 + 0.3 * i) + i * 2.1) * 0.55 + math.pi / 2
            abertura = 0.11 + 0.05 * grave
            comp = h * 1.4
            p0 = (int(w * x0), -10)
            p1 = (int(p0[0] + math.cos(ang - abertura) * comp), int(p0[1] + math.sin(ang - abertura) * comp))
            p2 = (int(p0[0] + math.cos(ang + abertura) * comp), int(p0[1] + math.sin(ang + abertura) * comp))
            cv2.fillPoly(luz, [np.array([p0, p1, p2])], _cor(self.matiz + i * 0.33, 0.8))
        intensidade = (0.18 + 0.35 * self.pulso + 0.15 * grave + 0.25 * energia) * (1 - 0.8 * tensao)
        frame = cv2.addWeighted(frame, 1.0, cv2.blur(luz, (31, 31)), intensidade, 0)
        # borda da tela pulsa na cor da batida
        cor = np.array(_cor(self.matiz), np.float32)
        frame = np.clip(frame + self._mask_vinheta(h, w) * cor * (0.12 + 0.55 * self.pulso), 0, 255).astype(np.uint8)
        return frame

    def _camada(self, frame, h, w, td, grave, energia, tensao, qualidade):

        # 3) rastros dos dedos, ondas e particulas (com brilho)
        camada = np.zeros_like(frame)
        for i, d in enumerate(self.dedos):
            pts = list(d)
            c = _cor(self.matiz + i * 0.08)
            for j in range(1, len(pts)):
                esp = 1 + int(j / len(pts) * (4 + grave * 8 + energia * 16))
                cv2.line(camada, pts[j - 1], pts[j], c, esp, cv2.LINE_AA)
        for x, y, r, vida, c, esp in self.ondas:
            cv2.circle(camada, (int(x), int(y)), int(r), tuple(int(v * vida) for v in c),
                       max(1, int(esp * vida)), cv2.LINE_AA)
        for x, y, _, _, vida, c in self.particulas:
            cv2.circle(camada, (int(x), int(y)), int(2 + 5 * vida), c, -1, cv2.LINE_AA)
        if tensao > 0.02 and self.dedos[1]:
            # "carregando o drop": anel que fecha e esquenta conforme a tensao sobe
            cx, cy = self.dedos[1][-1]
            r = int(90 * (1 - tensao) + 14)
            c = _cor(0.6 - 0.6 * tensao)
            cv2.circle(camada, (cx, cy), r, c, 3 + int(5 * tensao), cv2.LINE_AA)
            cv2.ellipse(camada, (cx, cy), (r + 14, r + 14), -90, 0, 360 * tensao, (255, 255, 255), 3, cv2.LINE_AA)
        if qualidade >= 2:
            pequeno = cv2.GaussianBlur(cv2.resize(camada, (w // 2, h // 2)), (0, 0), 6)
            frame = cv2.add(frame, cv2.resize(pequeno, (w, h)))
        frame = cv2.add(frame, camada)

        # 4) drop: flash + aberracao cromatica
        if self.flash > 0.05:
            frame = cv2.addWeighted(frame, 1.0, np.full_like(frame, 255), 0.55 * self.flash, 0)
        if td < 0.6:
            s = int(14 * (1 - td / 0.6))
            b, g, r = cv2.split(frame)
            frame = cv2.merge([np.roll(b, s, axis=1), g, np.roll(r, -s, axis=1)])
        return frame
