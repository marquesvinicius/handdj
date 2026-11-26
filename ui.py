"""Interface: painel lateral (PIL, fonte Segoe UI), rastro luminoso e particulas."""
import functools
import hashlib
import io
import math
import random
import threading
from collections import deque

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont


LARG_PAINEL = 380

FUNDO = (16, 16, 22)
CARTAO = (30, 30, 40)
TEXTO = (240, 240, 245)
CINZA = (140, 140, 160)
DESTAQUE = (255, 196, 40)      # amarelo
ACENTO = (0, 210, 255)         # ciano
QUENTE = (255, 80, 60)         # explosao


def _fonte(tam, negrito=False):
    nomes = (["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf", "DejaVuSans-Bold.ttf"]
             if negrito else ["C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"])
    for n in nomes:
        try:
            return ImageFont.truetype(n, tam)
        except OSError:
            pass
    return ImageFont.load_default()


F_TITULO, F_GRANDE, F_MEDIA, F_PEQ = _fonte(30, True), _fonte(21, True), _fonte(16), _fonte(14)

LEGENDA = [
    ("pinca:tensao", "Pinça + sobe", "tensão · solta = DROP"),
    ("pinca:afundar", "Pinça + desce", "afunda a música"),
    ("pinca:filtro", "Pinça + lado", "filtro ← abafa · fino →"),
    ("pinca:stutter", "Pinça + chacoalha", "stutter"),
    ("indicador", "Indicador + arrasta", "volume ↑ ↓"),
    ("aberta", "Mexer a mão", "energia · tranco = golpe"),
    ("punho", "Punho", "play / pause"),
    ("paz", "Paz e amor", "próxima"),
    ("joinha", "Joinha", "DJ: mais como essa"),
]

# ---------------- capas (Spotify) ----------------
_capas, _baixando = {}, set()


def _capa(url):
    if not url:
        return None
    if url in _capas:
        return _capas[url]
    if url not in _baixando:
        _baixando.add(url)

        def baixar():
            try:
                dados = requests.get(url, timeout=5).content
                img = Image.open(io.BytesIO(dados)).convert("RGB")
                _capas[url] = img.resize((210, 210))
            except Exception:
                _capas[url] = None
        threading.Thread(target=baixar, daemon=True).start()
    return None


@functools.lru_cache(maxsize=64)
def _capa_gerada(titulo, tam=210):
    """Capa para musicas locais: gradiente com cores tiradas do titulo."""
    h = hashlib.md5(titulo.encode()).digest()
    c1, c2 = np.array(list(h[:3]), float), np.array(list(h[3:6]), float)
    t = np.linspace(0, 1, tam)[:, None, None]
    grad = (c1 * (1 - t) + c2 * t).repeat(tam, axis=1).astype(np.uint8)
    img = Image.fromarray(grad)
    d = ImageDraw.Draw(img)
    letra = (titulo.strip() or "?")[0].upper()
    d.text((tam / 2, tam / 2), letra, font=_fonte(110, True), fill=(255, 255, 255), anchor="mm")
    return img


def _cortar(d, s, fonte, larg):
    if d.textlength(s, font=fonte) <= larg:
        return s
    while s and d.textlength(s + "…", font=fonte) > larg:
        s = s[:-1]
    return s + "…"


def _quebrar(d, s, fonte, larg, max_linhas):
    linhas, atual = [], ""
    for p in s.split():
        teste = (atual + " " + p).strip()
        if d.textlength(teste, font=fonte) <= larg:
            atual = teste
        else:
            linhas.append(atual)
            atual = p
    linhas.append(atual)
    if len(linhas) > max_linhas:
        linhas = linhas[:max_linhas]
        linhas[-1] = _cortar(d, linhas[-1] + " …", fonte, larg)
    return linhas


def painel(info, gesto, energia, valor, rotulo, explosao, dj_msg, dj_estado, digitando, pedido,
           modo, alt=720):
    img = Image.new("RGB", (LARG_PAINEL, alt), FUNDO)
    d = ImageDraw.Draw(img)
    x, w = 24, LARG_PAINEL - 48

    d.text((x, 16), "DJ de Mão", font=F_TITULO, fill=DESTAQUE)
    d.text((x, 54), f"Redes Neurais + SLM  ·  {modo}", font=F_PEQ, fill=CINZA)

    # capa + musica
    capa = _capa(info.get("capa")) or _capa_gerada(info.get("titulo", "?"))
    img.paste(capa.resize((112, 112)), (x, 84))
    tx = x + 126
    d.text((tx, 86), "PAUSADO" if info.get("pausado") else "TOCANDO", font=F_PEQ,
           fill=CINZA if info.get("pausado") else ACENTO)
    for i, linha in enumerate(_quebrar(d, info.get("titulo", ""), F_GRANDE, w - 126, 2)):
        d.text((tx, 106 + i * 26), linha, font=F_GRANDE, fill=TEXTO)
    d.text((tx, 164), _cortar(d, info.get("artista", ""), F_MEDIA, w - 126), font=F_MEDIA, fill=CINZA)

    # medidores
    def barra(y, nome, v, cor, rot):
        d.text((x, y), nome, font=F_PEQ, fill=CINZA)
        d.text((x + w, y), rot, font=F_PEQ, fill=cor if v > 0.05 else CINZA, anchor="ra")
        d.rounded_rectangle((x, y + 20, x + w, y + 30), 5, fill=CARTAO)
        if v > 0.01:
            d.rounded_rectangle((x, y + 20, x + max(10, int(w * min(v, 1))), y + 30), 5, fill=cor)

    barra(210, "Energia", energia, ACENTO if explosao < 0.3 else QUENTE,
          "DROP!" if explosao > 0.6 else "GOLPE!" if explosao > 0.3 else f"{energia:.0%}")
    em_pinca = (gesto or "").startswith("pinca")
    barra(246, "Efeito" if not gesto == "indicador" else "Volume", valor,
          QUENTE if (em_pinca and valor > 0.3) else DESTAQUE,
          ("solta pro drop!" if gesto == "pinca:tensao" and valor > 0.3 else rotulo) or "faça a pinça")

    # legenda dos gestos (acende o ativo)
    y = 292
    for classe, nome, acao in LEGENDA:
        ativo = classe == gesto or (gesto == "pinca" and classe.startswith("pinca"))
        if ativo:
            d.rounded_rectangle((x - 8, y - 3, x + w + 8, y + 23), 7, fill=(60, 50, 20))
        d.text((x, y), nome, font=F_MEDIA, fill=DESTAQUE if ativo else TEXTO)
        d.text((x + w, y + 2), acao, font=F_PEQ, fill=DESTAQUE if ativo else CINZA, anchor="ra")
        y += 27

    # balao do DJ
    y = 543
    d.text((x, y), "DJ (Qwen3 local)", font=F_PEQ, fill=CINZA)
    d.rounded_rectangle((x, y + 20, x + w, y + 100), 12, fill=CARTAO)
    txt = "Pensando na próxima…" if dj_estado == "pensando" else (
        dj_msg or "Faça joinha ou aperte Enter e me peça uma vibe.")
    for i, linha in enumerate(_quebrar(d, txt, F_MEDIA, w - 24, 3)):
        d.text((x + 12, y + 30 + i * 21), linha, font=F_MEDIA,
               fill=DESTAQUE if dj_estado == "pensando" else TEXTO)

    # caixa de pedido
    y = alt - 56
    d.rounded_rectangle((x, y, x + w, y + 38), 10, outline=DESTAQUE if digitando else CARTAO, width=2)
    if digitando:
        d.text((x + 12, y + 9), _cortar(d, pedido, F_MEDIA, w - 40) + "▏", font=F_MEDIA, fill=TEXTO)
    else:
        d.text((x + 10, y + 11), "Enter DJ  ·  ← → faixas  ·  F tela  ·  V painel", font=F_PEQ, fill=CINZA)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ---------------- efeitos sobre a webcam ----------------
class Efeitos:
    def __init__(self):
        self.rastro = deque(maxlen=28)
        self.particulas = []

    def atualizar(self, ponto, dinamica, explosao_nova, segurando=False):
        if ponto is not None:
            self.rastro.append(ponto)
        elif self.rastro:
            self.rastro.popleft()
        if explosao_nova and ponto is not None:
            for _ in range(70):
                a, v = random.uniform(0, 2 * math.pi), random.uniform(6, 22)
                self.particulas.append([ponto[0], ponto[1], math.cos(a) * v, math.sin(a) * v, 1.0])
        for p in self.particulas:
            p[0] += p[2]; p[1] += p[3]; p[3] += 0.6; p[2] *= 0.96; p[4] -= 0.03
        self.particulas = [p for p in self.particulas if p[4] > 0]

    def desenhar(self, frame, dinamica, nivel, segurando=False):
        camada = np.zeros_like(frame)
        if segurando and self.rastro:
            # anel de "pegou a musica" + medidor vertical ao lado da mao
            cx, cy = self.rastro[-1]
            cv2.circle(camada, (cx, cy), 34, (40, 200, 255), 3, cv2.LINE_AA)
            x0, y0, y1 = cx + 55, cy - 90, cy + 90
            cv2.rectangle(camada, (x0, y0), (x0 + 12, y1), (90, 90, 90), 2)
            topo = int(y1 - dinamica * (y1 - y0))
            cv2.rectangle(camada, (x0 + 3, topo), (x0 + 9, y1 - 3), (40, 200, 255), -1)
        pts = list(self.rastro)
        # cor vai de ciano (suave) a magenta (forte)
        cor = (int(255), int(210 * (1 - dinamica)), int(255 * dinamica))
        for i in range(1, len(pts)):
            esp = 2 + int(i / len(pts) * (10 + nivel * 60))
            cv2.line(camada, pts[i - 1], pts[i], cor, esp, cv2.LINE_AA)
        for x, y, _, _, vida in self.particulas:
            cv2.circle(camada, (int(x), int(y)), int(2 + 5 * vida), (60, 180, 255), -1, cv2.LINE_AA)
        brilho = cv2.GaussianBlur(camada, (0, 0), 9)
        return cv2.add(cv2.add(frame, brilho), camada)


def espectro(frame, esp):
    h, w = frame.shape[:2]
    n = len(esp)
    larg = w // n
    camada = frame.copy()
    for i, e in enumerate(esp):
        alt = int(e * 120)
        cor = (int(255 * (1 - i / n)), 120 + int(100 * e), int(255 * i / n))
        cv2.rectangle(camada, (i * larg + 2, h - alt), ((i + 1) * larg - 2, h), cor, -1)
    return cv2.addWeighted(camada, 0.55, frame, 0.45, 0)
