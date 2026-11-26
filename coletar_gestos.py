"""Grava exemplos de cada gesto para treinar a rede.

Uso: python coletar_gestos.py
  Teclas 1-4: comeca a gravar AMOSTRAS exemplos do gesto correspondente
  q: sair
Dica: durante a gravacao, mexa a mao (perto/longe, inclinada, as duas maos).
"""
import csv
import time

import cv2

import config
from maos import DetectorMaos, abrir_camera, features

AMOSTRAS = 250

nomes = list(config.GESTOS)
config.DADOS_GESTOS.parent.mkdir(parents=True, exist_ok=True)
novo = not config.DADOS_GESTOS.exists()

contagem = {n: 0 for n in nomes}
if not novo:
    with open(config.DADOS_GESTOS, newline="") as f:
        for linha in csv.reader(f):
            if linha and linha[0] in contagem:
                contagem[linha[0]] += 1

cap = abrir_camera(config.CAMERA)
det = DetectorMaos()
gravando, restantes, inicio = None, 0, 0.0

with open(config.DADOS_GESTOS, "a", newline="") as f:
    w = csv.writer(f)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        lm, lado = det.processar(frame)
        if lm:
            det.desenhar(frame, lm)

        # 1.5 s de preparo antes de gravar
        if gravando and time.time() - inicio > 1.5 and lm:
            w.writerow([gravando, *features(lm, lado)])
            contagem[gravando] += 1
            restantes -= 1
            if restantes == 0:
                gravando = None

        y = 30
        for i, n in enumerate(nomes, 1):
            cv2.putText(frame, f"[{i}] {n}: {contagem[n]}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y += 30
        if gravando:
            msg = "PREPARE..." if time.time() - inicio <= 1.5 else f"GRAVANDO {gravando}: {restantes}"
            cv2.putText(frame, msg, (10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("Coleta de gestos - q para sair", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if not gravando and ord("1") <= k < ord("1") + len(nomes):
            gravando = nomes[k - ord("1")]
            restantes, inicio = AMOSTRAS, time.time()

cap.release()
cv2.destroyAllWindows()
print("Amostras por gesto:", contagem)
