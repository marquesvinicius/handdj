"""HandDJ - controle de musica por gestos (Redes Neurais) + DJ em linguagem natural (SLM).

Uso: python app_simples.py      (um modo so; os efeitos de disco exigem o audio local)

  ✊ punho                 -> tape stop / start          (Spotify: play / pause)
  👉 apontar pro lado      -> -> proxima  |  <- anterior   (indicador deitado, segura ~0,3 s)
  ✋ desenhar circulos     -> scratch: a mao vira o disco (a posicao da musica segue a mao)
  ☝️ indicador arrastando  -> volume
  ✌️ paz arrastando        -> pitch  |  toque rapido (sem arrastar) = pitch normal
  👌 pinca (OK) e sobe     -> tensao (o grave some) | soltou = DROP do grave
  👍 joinha                -> (Spotify) DJ/SLM poe musicas parecidas LOGO DEPOIS da atual

Teclado: H ajuda | C configuracoes | M mini player | S Spotify | Enter pedido ao DJ | L limpar fila
         <- -> faixas | + - volume | R pitch normal | D diagnostico | F tela cheia | Q sair
Icones dos gestos: PNGs em icones/ (punho, apontar, giro, indicador, paz, pinca, joinha).
Sem icones/apontar.png, o app usa o indicador.png deitado.
"""
import json
import math
import queue
import threading
import time

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw

import config
import festa
import slm
import ui
from maos import DetectorMaos, abrir_camera, features, na_borda
from players import LocalPlayer, SpotifyPlayer

NOME = "HandDJ"
CAM_L, CAM_A = 960, 720
PASTA_ICONES = config.BASE / "icones"
ARQ_VISUAL = config.BASE / "config_visual.json"

# --- gatilho dos gestos ---
SEGURAR_S = 0.35       # o gesto precisa ficar firme esse tempo para disparar
LIBERAR_S = 0.6        # depois de disparar, so dispara de novo apos 0,6 s SEM o gesto
COOLDOWN_S = 1.2
CONF_MIN = 0.80
SENS_ARRASTO = 2.5     # volume/pitch por "altura de tela" arrastada
TOQUE_MAX_S = 1.0      # paz segurada menos que isso e quase sem mexer = "toque" (pitch normal)
FOLGA_S = 0.8          # um gesto de movimento por vez: depois que um termina, os outros esperam isso
FOLGA_DROP_S = 1.0     # depois do drop a mao abre e mexe: espera mais antes de aceitar scratch/swipe
SUMIU_S = 0.25         # o arrasto tolera a rede "piscar" outro gesto por esse tempo
PAROU_S = 0.3          # arrasto: dedo parado esse tempo = uma pausa (o valor que a pessoa quis)
PAROU_DIST = 0.012     # movimento menor que isso e tremor, nao arrasto
VOLTA_ATE_S = 0.7      # soltou ate esse tempo depois de o dedo voltar pro comeco = era so a volta, desfaz
VOLTA_FRACAO = 0.6     # "voltou" = refez pelo menos 60% do caminho de volta pro ponto onde comecou
ABERTA_FIRME_S = 0.25  # scratch so vale com a mao aberta sem parar ha pelo menos esse tempo

# --- trajeto reto da mao (so para nao confundir com circulo e para o diagnostico) ---
SWIPE_JANELA = 0.35
SWIPE_DIST = 0.10
SWIPE_VEL = 0.6
SWIPE_RETO = 0.88      # trajeto quase reto (deslocamento / caminho); circulo nao conta como swipe

# --- desenhar circulos (scratch) ---
GIRO_JANELA = 0.45
GIRO_RAIO_MIN = 0.035
GIRO_ZONA = 0.25       # voltas/s abaixo disso nao contam
GIRO_JANELA_INICIO = 1.0   # para COMECAR o scratch: um circulo de verdade nesse tempo...
GIRO_INICIO = 1.25 * math.pi  # ...de pelo menos 225 graus
SEG_VOLTA = 1.2        # uma volta da mao = 1,2 s de musica (como um disco de vinil na mao)
SCR_PARADO_S = 0.8     # mao parada esse tempo durante o scratch = solta o disco
SCR_TREMOR = 0.03      # giro menor que isso por quadro (radianos) e tremor da mao: nao mexe o disco
BARRA_A = 104          # altura da barra de gestos no topo da camera

# --- pinca ---
PINCA_FECHA = getattr(config, "PINCA_FECHA", 0.35)
PINCA_ABRE = getattr(config, "PINCA_ABRE", 0.55)
SENS_TENSAO = 2.2

COR = (255, 196, 40)          # amarelo (identidade)
COR_SPOTIFY = (30, 215, 96)
COR_EFEITO = (255, 64, 170)   # magenta: gestos de efeito de disco
MINI_L, MINI_CAM_A, MINI_BARRA = 420, 315, 96
NOMES_GESTO = {"punho": "Punho", "paz": "Paz e amor", "indicador": "Indicador", "joinha": "Joinha",
               "apontar": "Apontar", "giro": "Círculos", "pinca": "Pinça"}
OUTROS = ("punho", "indicador", "paz", "joinha", "apontar_direita", "apontar_esquerda")   # nao sao mao aberta


PITCH_TRAVA = (0.38, 0.62)   # faixa do "slider" do pitch que fica grudada no 1.00x


def pitch_de(v):
    a, b = PITCH_TRAVA
    if v < a:
        return 0.7 + 0.3 * v / a
    if v > b:
        return 1.0 + 0.3 * (v - b) / (1 - b)
    return 1.0


def v_de_pitch(p):
    a, b = PITCH_TRAVA
    if p < 1.0:
        return (p - 0.7) / 0.3 * a
    if p > 1.0:
        return b + (p - 1.0) / 0.3 * (1 - b)
    return 0.5


def bgr(c):
    return (c[2], c[1], c[0])


# ---------------------------------------------------------------------------------------------
# Regras de gesto
# ---------------------------------------------------------------------------------------------
class Gatilho:
    """Dispara cada gesto uma unica vez: segura -> dispara -> trava ate soltar de verdade."""

    def __init__(self):
        self.atual, self.desde = None, 0.0
        self.travado, self.sem_travado_desde = None, None
        self.t_ultima = -10.0

    def atualizar(self, gesto, agora):
        if gesto != self.atual:
            self.atual, self.desde = gesto, agora
        if self.travado is not None:
            if gesto == self.travado:
                self.sem_travado_desde = None
            else:
                self.sem_travado_desde = self.sem_travado_desde or agora
                if agora - self.sem_travado_desde >= LIBERAR_S:
                    self.travado, self.sem_travado_desde = None, None
        if gesto is None or gesto == self.travado:
            return None, 0.0
        progresso = min(1.0, (agora - self.desde) / SEGURAR_S)
        if progresso >= 1.0 and agora - self.t_ultima >= COOLDOWN_S:
            self.travado, self.t_ultima = gesto, agora
            return gesto, 1.0
        return None, progresso


def medir_swipe(hist, agora, janela=SWIPE_JANELA):
    """(dx, dy, velocidade horizontal, retidao do trajeto)."""
    pts = [h for h in hist if agora - h[0] < janela]
    if len(pts) < 3:
        return 0.0, 0.0, 0.0, 0.0
    dx = pts[-1][1] - pts[0][1]
    dy = pts[-1][2] - pts[0][2]
    caminho = sum(math.dist(pts[k][1:3], pts[k + 1][1:3]) for k in range(len(pts) - 1))
    reto = math.hypot(dx, dy) / max(caminho, 1e-6)
    return dx, dy, abs(dx) / max(pts[-1][0] - pts[0][0], 1e-3), reto


def medir_circulo(hist, agora, janela=GIRO_JANELA, giro_min=math.pi / 2):
    pts = [h for h in hist if agora - h[0] < janela]
    if len(pts) < 6:
        return 0.0, 0.0
    t = np.array([p[0] for p in pts])
    x = np.array([p[1] for p in pts]) * (4 / 3)
    y = np.array([p[2] for p in pts])
    cx, cy = x.mean(), y.mean()
    dist = np.hypot(x - cx, y - cy)
    r = float(dist.mean())
    if r < GIRO_RAIO_MIN or dist.std() / r > 0.5:
        return 0.0, r
    ang = np.unwrap(np.arctan2(y - cy, x - cx))
    giro = ang[-1] - ang[0]
    if abs(giro) < giro_min:
        return 0.0, r
    return float(giro / (2 * math.pi) / max(t[-1] - t[0], 1e-3)), r


def ponto_antes_da_volta(eventos, y0, t_fim):
    """Arrasto: eventos = (t, y) a cada movimento do dedo. Se o ultimo movimento antes de soltar foi o dedo
    voltando para perto de onde comecou, depois de uma pausa, devolve o y da pausa (o valor que a pessoa quis).
    Senao None: o ajuste fica como esta (correcao fina, ou soltou parado)."""
    if len(eventos) < 3 or t_fim - eventos[-1][0] > VOLTA_ATE_S:
        return None
    for k in range(len(eventos) - 1, 0, -1):          # ultima pausa entre movimentos
        if eventos[k][0] - eventos[k - 1][0] >= PAROU_S:
            y_pausa = eventos[k - 1][1]
            break
    else:
        return None
    ida = y_pausa - y0
    if abs(ida) < 0.03:
        return None
    voltou = (y_pausa - eventos[-1][1]) / ida
    return y_pausa if voltou >= VOLTA_FRACAO else None


class _Pt:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _Mao:
    def __init__(self, pontos):
        self.landmark = pontos


def apontando(lm, lado, modelo):
    """Indicador apontando pro lado -> "direita" | "esquerda" | None.

    A rede foi treinada com o dedo pra cima e nao e invariante a rotacao: o indicador deitado ela le como
    punho ou paz. Entao, se o dedo esta esticado na horizontal, giramos os 21 pontos em volta do pulso ate o
    dedo ficar em pe e perguntamos a rede se e o indicador."""
    p = lm.landmark
    vx, vy = (p[8].x - p[5].x) * (4 / 3), p[8].y - p[5].y          # base -> ponta do indicador (sem distorcer)
    if abs(vx) < 1.2 * abs(vy):
        return None                                                  # dedo nao esta na horizontal (~40 graus)
    tam = math.hypot((p[9].x - p[0].x) * (4 / 3), p[9].y - p[0].y)
    if tam < 1e-6 or math.hypot(vx, vy) < 0.5 * tam:
        return None                                                  # dedo dobrado (punho de lado)
    giro = -math.pi / 2 - math.atan2(vy, vx)                         # quanto girar para o dedo apontar pra cima
    c, s = math.cos(giro), math.sin(giro)
    ox, oy = p[0].x * (4 / 3), p[0].y
    pontos = []
    for q in p:
        x, y = q.x * (4 / 3) - ox, q.y - oy
        pontos.append(_Pt((x * c - y * s + ox) * (3 / 4), x * s + y * c + oy, q.z))
    prob = modelo.predict_proba([features(_Mao(pontos), lado)])[0]
    i = int(np.argmax(prob))
    if modelo.classes_[i] == "indicador" and prob[i] >= CONF_MIN:
        return "direita" if vx > 0 else "esquerda"
    return "?"      # dedo deitado mas nao e o indicador: melhor nenhum gesto do que ler punho/paz por engano


def pinca_abertura(lm):
    p = lm.landmark
    tam = max(math.dist((p[0].x, p[0].y), (p[9].x, p[9].y)), 1e-6)
    medio = math.dist((p[0].x, p[0].y), (p[12].x, p[12].y)) / tam
    if medio < 1.5:
        return 9.9
    return math.dist((p[4].x, p[4].y), (p[8].x, p[8].y)) / tam


# ---------------------------------------------------------------------------------------------
# Configuracoes visuais e icones
# ---------------------------------------------------------------------------------------------
def carregar_visual():
    padrao = {"qualidade": 2, "pontos": True, "espectro": True}
    try:
        padrao.update(json.loads(ARQ_VISUAL.read_text(encoding="utf-8")))
    except Exception:
        pass
    return padrao


def salvar_visual(v):
    try:
        ARQ_VISUAL.write_text(json.dumps(v, indent=2), encoding="utf-8")
    except Exception:
        pass


_icones = {}


def icone(chave, tam, estado="normal"):
    """Icone PIL RGBA quadrado (recorta a borda transparente e centraliza sem distorcer).
    estado: normal | apagado (meio transparente) | off (cinza, indisponivel)"""
    k = (chave, tam, estado)
    if k in _icones:
        return _icones[k]
    img = None
    arq = PASTA_ICONES / f"{chave}.png"
    deitar = chave == "apontar" and not arq.exists()      # sem icone proprio: indicador deitado pra direita
    if deitar:
        arq = PASTA_ICONES / "indicador.png"
    try:
        if arq.exists():
            base = Image.open(arq).convert("RGBA")
            if deitar:
                base = base.rotate(-90, expand=True)
            caixa = base.getchannel("A").point(lambda a: 255 if a > 60 else 0).getbbox()
            if caixa:
                base = base.crop(caixa)
            w, h = base.size
            f = min(tam / h, tam * 1.6 / w)        # mesma altura pra todos; icones largos (swipe) ficam mais largos
            base = base.resize((max(1, int(w * f)), max(1, int(h * f))), Image.LANCZOS)
            larg = max(tam, base.width)
            img = Image.new("RGBA", (larg, tam), (0, 0, 0, 0))
            img.paste(base, ((larg - base.width) // 2, (tam - base.height) // 2), base)
            if estado != "normal":
                r, g, b, a = img.split()
                if estado == "off":
                    cinza = img.convert("L")
                    r = g = b = cinza
                    a = a.point(lambda v: int(v * 0.22))
                else:
                    a = a.point(lambda v: int(v * 0.45))
                img = Image.merge("RGBA", (r, g, b, a))
    except Exception:
        img = None
    _icones[k] = img
    return img


def icone_bgra(chave, tam):
    k = ("np", chave, tam)
    if k not in _icones:
        im = icone(chave, tam)
        _icones[k] = None if im is None else np.array(im)[:, :, [2, 1, 0, 3]]
    return _icones[k]


def colar(frame, bgra, x, y):
    """Cola uma imagem BGRA no frame (com transparencia), cortando o que sair da tela."""
    if bgra is None:
        return
    h, w = bgra.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    pedaco = bgra[y0 - y:y1 - y, x0 - x:x1 - x]
    a = pedaco[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = (roi * (1 - a) + pedaco[:, :, :3] * a).astype(np.uint8)


GESTOS = [  # (chave, nome, acao local, acao Spotify; None = indisponivel)
    ("punho", "Punho", "tape stop/start", "play / pause"),
    ("apontar", "Apontar ← →", "trocar faixa", "trocar faixa"),
    ("giro", "Círculos", "scratch", None),
    ("indicador", "Indicador", "volume", "volume"),
    ("paz", "Paz e amor", "pitch · toque=1x", None),
    ("pinca", "Pinça e sobe", "solta = drop", None),
    ("joinha", "Joinha", None, "DJ recomenda"),
]
_barras = {}


def barra_gestos(spotify, ativo):
    """Barra horizontal com os 7 gestos no topo da camera (BGRA, guardada em cache)."""
    k = (spotify, ativo)
    if k in _barras:
        return _barras[k]
    img = Image.new("RGBA", (CAM_L, BARRA_A), (8, 8, 11, 232))
    d = ImageDraw.Draw(img)
    cel = CAM_L / len(GESTOS)
    f_nome, f_acao = ui._fonte(14, True), ui._fonte(12)
    for i, (chave, nome, a_local, a_sp) in enumerate(GESTOS):
        acao = a_sp if spotify else a_local
        x0, cx = int(i * cel), int(i * cel + cel / 2)
        on, off = chave == ativo and acao, acao is None
        if on:
            d.rounded_rectangle((x0 + 5, 5, int(x0 + cel) - 5, BARRA_A - 5), 12,
                                fill=(*[int(c * 0.35) for c in COR], 230), outline=(*COR, 255), width=2)
        ic = icone(chave, 46, "normal" if on else ("off" if off else "apagado"))
        if ic:
            img.alpha_composite(ic, (cx - ic.width // 2, 9))
        cor_n = (90, 90, 100) if off else (COR if on else ui.TEXTO)
        d.text((cx, 66), nome, font=f_nome, fill=(*cor_n, 255), anchor="mm")
        d.text((cx, 85), "só no Spotify" if off and not spotify else ("só no áudio local" if off else acao),
               font=f_acao, fill=(*((80, 80, 92) if off else (COR if on else ui.CINZA)), 255), anchor="mm")
    arr = np.array(img)[:, :, [2, 1, 0, 3]]
    _barras[k] = arr
    return arr


# ---------------------------------------------------------------------------------------------
# Desenho
# ---------------------------------------------------------------------------------------------
def _botao(d, caixa, texto, cor, cheio=False):
    d.rounded_rectangle(caixa, 8, fill=cor if cheio else None, outline=cor, width=2)
    d.text(((caixa[0] + caixa[2]) / 2, (caixa[1] + caixa[3]) / 2), texto, font=ui.F_PEQ,
           fill=ui.FUNDO if cheio else cor, anchor="mm")


def _barra(d, x, y, w, nome, valor, txt, cor, ativo=False, apagada=False):
    d.text((x, y), nome, font=ui.F_PEQ, fill=cor if ativo else (90, 90, 100) if apagada else ui.CINZA)
    d.text((x + w, y), txt, font=ui.F_PEQ, fill=(90, 90, 100) if apagada else ui.TEXTO, anchor="ra")
    d.rounded_rectangle((x, y + 19, x + w, y + 27), 4, fill=ui.CARTAO)
    if not apagada:
        d.rounded_rectangle((x, y + 19, x + max(8, int(w * min(valor, 1))), y + 27), 4, fill=cor)


def _nota(d, cx, cy, tam, cor):
    """Icone generico de musica (duas colcheias) desenhado a mao."""
    r = tam * 0.17
    for ox in (-tam * 0.22, tam * 0.22):
        d.ellipse((cx + ox - r * 1.2, cy + tam * 0.18 - r, cx + ox + r * 0.8, cy + tam * 0.18 + r), fill=cor)
        d.line((cx + ox + r * 0.7, cy + tam * 0.18, cx + ox + r * 0.7, cy - tam * 0.3), fill=cor, width=3)
    d.line((cx - tam * 0.22 + r * 0.7, cy - tam * 0.3, cx + tam * 0.22 + r * 0.7, cy - tam * 0.38),
           fill=cor, width=5)


def _tecla(d, x, y, tecla, rotulo, ativo=True):
    """Chip de atalho: [H] Ajuda. Retorna a caixa clicavel."""
    f_t, f_r = ui._fonte(12, True), ui._fonte(13)
    lt = max(22, int(d.textlength(tecla, font=f_t)) + 12)
    cor = ui.TEXTO if ativo else (90, 90, 100)
    d.rounded_rectangle((x, y, x + lt, y + 22), 5, fill=(44, 44, 54))
    d.rectangle((x + 2, y + 20, x + lt - 2, y + 22), fill=(30, 30, 38))      # "sombra" de tecla
    d.text((x + lt / 2, y + 10), tecla, font=f_t, fill=cor, anchor="mm")
    d.text((x + lt + 7, y + 11), rotulo, font=f_r, fill=ui.CINZA if ativo else (90, 90, 100), anchor="lm")
    return (x, y - 3, x + lt + 8 + int(d.textlength(rotulo, font=f_r)), y + 25)


def painel(spotify, info, ativo, volume, pitch, tensao, fila, dj_msg, dj_estado, digitando, pedido,
           limpando, botoes):
    img = Image.new("RGB", (ui.LARG_PAINEL, CAM_A), ui.FUNDO)
    d = ImageDraw.Draw(img)
    x, w = 24, ui.LARG_PAINEL - 48
    cor_modo = COR_SPOTIFY if spotify else COR
    d.rectangle((0, 0, ui.LARG_PAINEL, 5), fill=cor_modo)

    # cabecalho: nome + modo
    d.text((x, 16), NOME, font=ui.F_TITULO, fill=COR)
    d.text((x, 54), "Redes Neurais + SLM", font=ui.F_PEQ, fill=(100, 100, 112))
    rot = "Spotify conectado" if spotify else "Áudio local"
    logo = icone("spotify", 18) if spotify else None
    lp = int(d.textlength(rot, font=ui.F_PEQ)) + (40 if logo else 34)
    pil = (x + w - lp, 22, x + w, 48)
    d.rounded_rectangle(pil, 13, fill=tuple(int(c * 0.22) for c in cor_modo), outline=cor_modo, width=1)
    if logo:                                       # selo: icone do Spotify + "Spotify conectado"
        img.paste(logo, (pil[0] + 8, 26), logo)
        d.text((pil[0] + 31, 35), rot, font=ui.F_PEQ, fill=cor_modo, anchor="lm")
    else:
        d.ellipse((pil[0] + 11, 31, pil[0] + 19, 39), fill=cor_modo)
        d.text((pil[0] + 25, 35), rot, font=ui.F_PEQ, fill=cor_modo, anchor="lm")

    # tocando agora
    y = 84
    d.rounded_rectangle((x, y, x + w, y + 132), 14, fill=ui.CARTAO)
    capa = ui._capa(info.get("capa")) or ui._capa_gerada(info.get("titulo", "?"))
    img.paste(capa.resize((108, 108)), (x + 12, y + 12))
    tx, tw = x + 134, w - 146
    pausado = info.get("pausado")
    d.text((tx, y + 14), "PAUSADO" if pausado else "● TOCANDO", font=ui._fonte(12, True),
           fill=ui.CINZA if pausado else ui.ACENTO)
    for i, linha in enumerate(ui._quebrar(d, info.get("titulo", ""), ui.F_GRANDE, tw, 2)):
        d.text((tx, y + 34 + i * 25), linha, font=ui.F_GRANDE, fill=ui.TEXTO)
    for i, linha in enumerate(ui._quebrar(d, info.get("artista", ""), ui.F_PEQ, tw, 2)):
        d.text((tx, y + 88 + i * 18), linha, font=ui.F_PEQ, fill=ui.CINZA)

    _barra(d, x, 230, w // 2 - 10, "Volume", volume, f"{volume:.0%}", COR, ativo == "indicador")
    if tensao > 0:
        _barra(d, x + w // 2 + 10, 230, w // 2 - 10, "Tensão", tensao, f"{tensao:.0%}", COR_EFEITO, True)
    else:
        _barra(d, x + w // 2 + 10, 230, w // 2 - 10, "Pitch", v_de_pitch(pitch), f"{pitch:.2f}x",
               COR_EFEITO, ativo == "paz", apagada=spotify)
        xm = x + w // 2 + 10 + (w // 2 - 10) // 2
        d.rectangle((xm - 1, 246, xm + 1, 260), fill=ui.TEXTO if pitch == 1.0 else (90, 90, 100))

    # campo de pedido ao DJ: quebra em ate 4 linhas e cresce para cima (o cartao do DJ sobe junto)
    linhas_pedido, extra = [], 0
    if spotify and digitando:
        linhas_pedido = ui._quebrar(d, pedido, ui.F_MEDIA, w - 50, 99)[-4:]   # texto longo: mostra o final
        linhas_pedido[-1] += (" " if pedido.endswith(" ") else "") + "|"
        extra = 21 * (len(linhas_pedido) - 1)

    # fila
    y = 282
    d.text((x, y), "A seguir", font=ui._fonte(16, True), fill=ui.TEXTO)
    if fila:
        d.text((x + 74, y + 2), str(len(fila)), font=ui.F_PEQ, fill=ui.CINZA)
    if spotify:
        caixa = (x + w - 92, y - 2, x + w, y + 22)
        _botao(d, caixa, "limpando…" if limpando else "Limpar", ui.CINZA if limpando else COR)
        if not limpando:
            botoes["limpar"] = caixa
    linhas = (6 - math.ceil(extra / 21)) if spotify else 10
    yl = y + 30
    if fila:
        for i, nome in enumerate(fila[:linhas]):
            d.text((x, yl + i * 21), f"{i + 1:>2}", font=ui.F_PEQ, fill=(100, 100, 112))
            d.text((x + 24, yl + i * 21), ui._cortar(d, nome, ui.F_PEQ, w - 24), font=ui.F_PEQ, fill=ui.TEXTO)
        if len(fila) > linhas:
            d.text((x + 24, yl + linhas * 21), f"+ {len(fila) - linhas} músicas", font=ui.F_PEQ, fill=ui.CINZA)
    else:
        d.text((x, yl), "fila vazia — faça joinha ou peça ao DJ" if spotify else "coloque músicas na pasta mp3-musics",
               font=ui.F_PEQ, fill=(100, 100, 112))

    if spotify:
        # DJ: mensagem + campo de pedido
        y = 478 - extra
        d.rounded_rectangle((x, y, x + w, 606), 14, fill=ui.CARTAO)
        d.text((x + 14, y + 10), "DJ", font=ui._fonte(14, True), fill=COR_SPOTIFY)
        d.text((x + 38, y + 11), "Qwen3 local · só músicas reais", font=ui.F_PEQ, fill=ui.CINZA)
        padrao = "Faça joinha para tocar parecidas logo depois desta, ou Enter para pedir uma vibe."
        txt = "Pensando na próxima…" if dj_estado == "pensando" else (dj_msg or padrao)
        for i, linha in enumerate(ui._quebrar(d, txt, ui.F_PEQ, w - 28, 2)):
            d.text((x + 14, y + 36 + i * 19), linha, font=ui.F_PEQ,
                   fill=COR if dj_estado == "pensando" else ui.TEXTO)
        campo = (x + 10, y + 84, x + w - 10, 596)
        d.rounded_rectangle(campo, 10, fill=ui.FUNDO, outline=COR_SPOTIFY if digitando else (52, 52, 62), width=2)
        if digitando:
            for i, linha in enumerate(linhas_pedido):
                d.text((campo[0] + 12, campo[1] + 6 + i * 21), linha, font=ui.F_MEDIA, fill=ui.TEXTO)
        else:
            d.text((campo[0] + 12, campo[1] + 9), "Enter  →  peça uma vibe…", font=ui.F_PEQ, fill=(100, 100, 112))
        y = 616
        d.text((x + w / 2, y + 8), "O Spotify não suporta os gestos de scratch, pitch e pinça",
               font=ui._fonte(12), fill=(120, 120, 132), anchor="mm")
    else:
        if dj_msg:
            d.text((x, 506), ui._cortar(d, dj_msg, ui.F_PEQ, w), font=ui.F_PEQ, fill=COR)
        # botao conectar Spotify
        y = 532
        d.text((x + w / 2, y + 6), "No Spotify, o DJ com IA recomenda músicas pra você", font=ui._fonte(12),
               fill=ui.CINZA, anchor="mm")
        bt = (x, y + 20, x + w, y + 70)
        d.rounded_rectangle(bt, 25, fill=COR_SPOTIFY)
        logo = icone("spotify", 36)
        if logo:
            d.ellipse((bt[0] + 7, bt[1] + 4, bt[0] + 49, bt[1] + 46), fill=(18, 18, 18))
            img.paste(logo, (bt[0] + 10, bt[1] + 7), logo)
        else:
            d.ellipse((bt[0] + 10, bt[1] + 7, bt[0] + 46, bt[1] + 43), fill=(18, 18, 18))
            _nota(d, bt[0] + 28, bt[1] + 25, 22, COR_SPOTIFY)
        d.text(((bt[0] + bt[2]) / 2 + 16, (bt[1] + bt[3]) / 2), "Conectar com o Spotify",
               font=ui._fonte(16, True), fill=(18, 18, 18), anchor="mm")
        botoes["spotify"] = bt
        d.text((x + w / 2, y + 86), "O Spotify não suporta os gestos de scratch, pitch e pinça",
               font=ui._fonte(12), fill=(120, 120, 132), anchor="mm")

    # atalhos do teclado (clicaveis)
    y = 646
    d.line((x, y, x + w, y), fill=(40, 40, 50), width=1)
    col = [x, x + 82, x + 166, x + 238]
    itens = [("H", "Ajuda", "ajuda"), ("C", "Config", "config"), ("M", "Mini", "mini"),
             ("F", "Tela cheia", "tela"), ("S", "Local" if spotify else "Spotify", "spotify")]
    if spotify:
        itens.append(("L", "Limpar", "limpar"))
    itens.append(("Q", "Sair", None))
    for i, (tecla, rotulo, chave) in enumerate(itens):
        caixa = _tecla(d, col[i % 4], y + 14 + (i // 4) * 30, tecla, rotulo)
        if chave:
            botoes[chave + "_t"] = caixa
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _overlay_base(frame, alfa=0.86):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return Image.blend(img, Image.new("RGB", img.size, ui.FUNDO), alfa)


def tela_ajuda(frame):
    img = _overlay_base(frame)
    d = ImageDraw.Draw(img)
    T, S, B = ui._fonte(30, True), ui._fonte(17), ui._fonte(17, True)
    x, y = 48, 34
    d.text((x, y), "Como usar o HandDJ", font=T, fill=COR)
    d.text((CAM_L - 48, y + 10), "H ou clique para fechar", font=ui.F_PEQ, fill=ui.CINZA, anchor="ra")
    y += 54

    def bloco(titulo, linhas, cor_t):
        nonlocal y
        d.text((x, y), titulo, font=B, fill=cor_t)
        y += 26
        for l in linhas:
            for k, parte in enumerate(ui._quebrar(d, l, S, CAM_L - 2 * x - 20, 3)):
                d.text((x + (16 if k else 0), y), ("• " if k == 0 else "") + parte, font=S, fill=ui.TEXTO)
                y += 23
        y += 10

    bloco("Gestos", [
        "Punho = tape stop/start (no Spotify, play/pause) · apontar o indicador pro lado = trocar de faixa "
        "(→ próxima, ← anterior) · "
        "indicador arrastando = volume · joinha (Spotify) = o DJ coloca músicas parecidas logo depois da atual.",
        "Scratch: comece desenhando círculos; a partir daí a mão é o disco — vai e volta = som vai e volta, "
        "mão parada = disco parado (parada por ~1 s solta o disco). Paz e amor arrastando = pitch "
        "(toque rápido volta ao normal) · pinça (OK) subindo = tensão; ao soltar, DROP.",
        "Cada gesto só age depois de ~0,3 s firme (o anel na mão enche) e não repete enquanto você segura."], COR)
    bloco("Áudio local × Spotify (tecla S)", [
        "Local: tudo funciona, inclusive os efeitos de disco, porque o próprio app processa o som.",
        "Spotify: player e DJ. Sem efeitos de disco porque a API do Spotify só controla o app, não dá acesso ao áudio.",
        "Limpar (botão ao lado de 'A seguir' ou tecla L) tira da fila as músicas do DJ que ainda não tocaram, "
        "sem dar play nem reiniciar a atual.",
        "Volume e play/pause no Spotify são feitos no seu PC (mixer do Windows e teclas de mídia): "
        "instantâneos e sem limite de requisições da API."], COR_SPOTIFY)
    bloco("DJ (SLM local, Qwen3)", [
        "Recomenda só músicas reais: o modelo traduz o pedido em estilo e clima e escolhe entre faixas de uma base "
        "aberta com ~72 mil músicas, sem inventar nomes.",
        "Pedido citando uma música (\"como stick season - noah kahan\" ou \"tipo Runaway de Kanye West\"): "
        "ela toca primeiro e depois vêm parecidas.",
        "Só no Spotify: no áudio local a playlist é a pasta mp3-musics, então não há o que recomendar."], COR_EFEITO)
    d.text((x, CAM_A - 42), "Teclas: H ajuda · C config · M mini · S Spotify · Enter pedido · L limpar fila · ← → faixas "
                            "· + − volume · R pitch normal · Q sair", font=ui.F_PEQ, fill=ui.CINZA)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def tela_config(frame, visual, fps, botoes):
    img = _overlay_base(frame)
    d = ImageDraw.Draw(img)
    T, S = ui._fonte(30, True), ui._fonte(18)
    x, y = 48, 36
    d.text((x, y), "Configurações", font=T, fill=COR)
    d.text((CAM_L - 48, y + 10), "C ou clique fora para fechar", font=ui.F_PEQ, fill=ui.CINZA, anchor="ra")
    y += 70

    def linha(rotulo, dica, opcoes, atual, chave):
        nonlocal y
        d.text((x, y), rotulo, font=S, fill=ui.TEXTO)
        d.text((x, y + 26), dica, font=ui.F_PEQ, fill=ui.CINZA)
        xb = CAM_L - 48
        for valor, txt in reversed(opcoes):
            larg = int(d.textlength(txt, font=ui.F_PEQ)) + 28
            caixa = (xb - larg, y + 4, xb, y + 36)
            _botao(d, caixa, txt, COR, cheio=(valor == atual))
            botoes[(chave, valor)] = caixa
            xb -= larg + 10
        y += 76

    linha("Efeitos visuais", "Luzes, brilho e rastros. Use 'Leve' se o PC engasgar.",
          [(0, "Desligado"), (1, "Leve"), (2, "Completo")], visual["qualidade"], "qualidade")
    linha("Pontos da mão", "Desenha o esqueleto detectado pelo MediaPipe.",
          [(False, "Ocultar"), (True, "Mostrar")], visual["pontos"], "pontos")
    linha("Barras de espectro", "Barras da música na parte de baixo da câmera.",
          [(False, "Ocultar"), (True, "Mostrar")], visual["espectro"], "espectro")
    d.text((x, y + 10), f"Desempenho atual: {fps:.0f} quadros por segundo", font=S, fill=ui.TEXTO)
    d.text((x, y + 40), "O limite costuma ser a câmera: mais luz no ambiente = mais quadros por segundo.",
           font=ui.F_PEQ, fill=ui.CINZA)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def mini_view(frame, info, ativo, volume, dj_estado, spotify, hover=False):
    cor = COR_SPOTIFY if spotify else COR
    cam = cv2.resize(frame, (MINI_L, MINI_CAM_A))
    img = Image.fromarray(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB))
    if hover:
        img = Image.blend(img, Image.new("RGB", img.size, ui.FUNDO), 0.55)
        d = ImageDraw.Draw(img)
        cx, cy = MINI_L // 2, MINI_CAM_A // 2
        caixa = (cx - 92, cy - 26, cx + 92, cy + 26)
        d.rounded_rectangle(caixa, 14, fill=ui.CARTAO, outline=COR, width=2)
        ix, iy, s = caixa[0] + 30, cy, 9
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            px, py = ix + sx * s, iy + sy * s
            d.line((px, py, px - sx * 7, py), fill=COR, width=3)
            d.line((px, py, px, py - sy * 7), fill=COR, width=3)
        d.text((caixa[0] + 52, cy), "Expandir", font=ui.F_GRANDE, fill=ui.TEXTO, anchor="lm")
    if ativo and not hover:
        ic = icone(ativo, 60)
        if ic:
            dd = ImageDraw.Draw(img)
            dd.rounded_rectangle((8, 8, 20 + ic.width, 80), 14, fill=ui.FUNDO, outline=COR, width=2)
            img.paste(ic, (14, 14), ic)
    barra = Image.new("RGB", (MINI_L, MINI_BARRA), ui.FUNDO)
    d = ImageDraw.Draw(barra)
    capa = ui._capa(info.get("capa")) or ui._capa_gerada(info.get("titulo", "?"))
    barra.paste(capa.resize((72, 72)), (12, 12))
    tx, w = 96, MINI_L - 96 - 12
    d.text((tx, 10), ui._cortar(d, info.get("titulo", ""), ui.F_MEDIA, w - 70), font=ui.F_MEDIA, fill=ui.TEXTO)
    d.text((tx + w, 12), "SPOTIFY" if spotify else "LOCAL", font=ui.F_PEQ, fill=cor, anchor="ra")
    if dj_estado == "pensando":
        sub, c2 = "DJ pensando na próxima…", COR
    elif ativo:
        sub, c2 = "Gesto: " + NOMES_GESTO.get(ativo, ativo), COR
    else:
        sub, c2 = ui._cortar(d, info.get("artista", ""), ui.F_PEQ, w), ui.CINZA
    d.text((tx, 34), sub, font=ui.F_PEQ, fill=c2)
    _barra(d, tx, 56, w, "Volume", volume, f"{volume:.0%}", COR)
    return np.vstack([cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), cv2.cvtColor(np.array(barra), cv2.COLOR_RGB2BGR)])


def tamanho_tela():
    try:
        import ctypes
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


def dentro(caixa, mx, my, dx=0):
    return caixa[0] + dx <= mx <= caixa[2] + dx and caixa[1] <= my <= caixa[3]


# ---------------------------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------------------------
def main():
    local = LocalPlayer()
    local.motor.efeitos = False
    spotify = None
    player = local
    modelo = joblib.load(config.MODELO_GESTOS)
    det = DetectorMaos()
    cap = abrir_camera(config.CAMERA)
    luzes, ouvido = festa.Festa(), festa.OuvidoSistema()
    gatilho = Gatilho()
    visual = carregar_visual()
    cv2.namedWindow(NOME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(NOME, CAM_L + ui.LARG_PAINEL, CAM_A)
    cliques, mouse = [], {"t": 0.0}

    def ao_mouse(ev, mx, my, _f, _p):
        if ev == cv2.EVENT_MOUSEMOVE:
            mouse["t"] = time.time()
        elif ev == cv2.EVENT_LBUTTONDOWN:
            cliques.append((mx, my))
    cv2.setMouseCallback(NOME, ao_mouse)

    respostas = queue.Queue()

    def perguntar_dj(funcao, *args, substituir=True):
        alvo = player

        def run():
            try:
                a = list(args)
                citada = None
                if funcao is slm.parecidas and hasattr(alvo, "enriquecer"):
                    a[0] = alvo.enriquecer(a[0])          # musica atual na hora + pistas de genero
                elif funcao is slm.montar_fila and hasattr(alvo, "musica_do_pedido"):
                    citada = alvo.musica_do_pedido(a[0])  # "como stick season - noah kahan": ela primeiro
                resp = slm.com_musica_citada(citada) if citada else funcao(*a, alvo.catalogo)
                fila = alvo.definir_fila(resp.get("musicas", []), substituir=substituir)
                com = resp.get("comentario", "") or "Pronto!"
                if fila and not substituir:
                    com += f"  (+{len(fila)} logo depois desta)"
                respostas.put(com if fila else "Não achei músicas pra isso, tenta outro pedido.")
            except Exception as e:
                respostas.put(f"DJ indisponível: o Ollama está rodando? ({type(e).__name__})")
        threading.Thread(target=run, daemon=True).start()

    hist, t_ult_mao = [], 0.0
    t_swipe, giro_vps, giro_r, t_giro = 0.0, 0.0, 0.0, 0.0
    t_swipe_vis = 0.0
    t_aberta, t_outro = 0.0, 0.0
    aberta_desde = None                 # desde quando a mao esta aberta sem outro gesto no meio
    modo, t_livre, t_visto = None, 0.0, 0.0   # gesto de movimento em curso: indicador|paz|giro|pinca
    scr = None                          # scratch: {"cx","cy","r","ang","acum","t_mov"} enquanto a mao e o disco
    pitch = 1.0
    arrasto = None                      # (gesto, y inicial, valor inicial, t inicial, y max desvio)
    segurando, y_pega, t_pega, tensao, explosao = False, 0.0, 0.0, 0.0, 0.0
    digitando, pedido = False, ""
    dj_msg, dj_estado = "", ""
    tela_cheia, diag, mini = False, False, False
    overlay = None
    botoes_painel, botoes_overlay = {}, {}
    fps, t_quadro = 15.0, time.time()

    def alternar_mini():
        nonlocal mini, tela_cheia
        mini = not mini
        if mini:
            if tela_cheia:
                tela_cheia = False
                cv2.setWindowProperty(NOME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            sw, sh = tamanho_tela()
            cv2.resizeWindow(NOME, MINI_L, MINI_CAM_A + MINI_BARRA)
            cv2.moveWindow(NOME, sw - MINI_L - 24, sh - (MINI_CAM_A + MINI_BARRA) - 90)
            cv2.setWindowProperty(NOME, cv2.WND_PROP_TOPMOST, 1)
        else:
            cv2.setWindowProperty(NOME, cv2.WND_PROP_TOPMOST, 0)
            cv2.resizeWindow(NOME, CAM_L + ui.LARG_PAINEL, CAM_A)
            cv2.moveWindow(NOME, 40, 40)

    def limpar_fila():
        nonlocal dj_msg
        if player is local:
            dj_msg = "Limpar fila é do Spotify: no áudio local a fila é a pasta mp3-musics."
        elif not player.limpando:
            player.limpar_fila()
            dj_msg = "Limpando a fila do Spotify…"

    def aplicar_arrasto(g, arr, y):
        nonlocal pitch
        v = float(np.clip(arr[2] + (arr[1] - y) * SENS_ARRASTO, 0, 1))
        if g == "indicador":
            player.definir_volume(v)
        else:
            pitch = pitch_de(v)                  # trava larga no 1.00x
            local.motor.pitch = pitch

    def resetar_pitch():
        nonlocal pitch, dj_msg
        pitch = 1.0
        local.motor.pitch = 1.0
        dj_msg = "Pitch de volta ao normal (1.00x)."

    def alternar_spotify():
        nonlocal player, spotify, dj_msg
        if player is local:
            try:
                spotify = spotify or SpotifyPlayer()
                local.motor.tocando = False
                player = spotify
                slm.aquecer()                      # o DJ ja fica pronto para o primeiro joinha
                dj_msg = "Spotify conectado: gestos controlam o Spotify; efeitos de disco ficam só no áudio local."
            except Exception as e:
                dj_msg = f"Não consegui conectar ao Spotify ({type(e).__name__}). Seguindo no áudio local."
        else:
            if not player.pausado:
                player.alternar()
            player = local
            dj_msg = "Áudio local: efeitos de disco liberados."

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(cv2.flip(frame, 1), (CAM_L, CAM_A))
        agora = time.time()
        fps = 0.9 * fps + 0.1 / max(agora - t_quadro, 1e-3)
        t_quadro = agora
        no_spotify = player is not local
        if not respostas.empty():
            dj_msg, dj_estado = respostas.get(), ""
            print("[DJ]", dj_msg)

        # --- gesto (rede neural) ---
        lm, lado = det.processar(frame)
        gesto, conf, lado_ap = None, 0.0, None
        borda = bool(lm) and na_borda(lm)
        if lm and not borda:
            prob = modelo.predict_proba([features(lm, lado)])[0]
            i = int(np.argmax(prob))
            conf = float(prob[i])
            if conf >= CONF_MIN:
                gesto = modelo.classes_[i]
            lado_ap = apontando(lm, lado, modelo)          # indicador deitado pro lado = trocar faixa
            if lado_ap:
                gesto = None if lado_ap == "?" else "apontar_" + lado_ap

        # um gesto de movimento por vez (volume, pitch, scratch, pinca, swipe nao se misturam)
        def livre(g):
            return modo == g or (modo is None and agora >= t_livre)

        def encerrar(g, folga=FOLGA_S):
            nonlocal modo, t_livre, hist, aberta_desde
            if modo == g:
                modo, t_livre = None, agora + folga
                hist = []          # o movimento de saida (ex.: abrir a mao no drop) nao conta pro proximo gesto
                aberta_desde = None   # depois de um gesto, a mao precisa abrir firme de novo

        # --- pinca (audio local) ---
        soltou = drop = False
        if not no_spotify and lm and not borda:
            ab = pinca_abertura(lm)
            if not segurando and ab < PINCA_FECHA and livre("pinca"):
                segurando, y_pega, t_pega = True, lm.landmark[9].y, agora
                modo = "pinca"
            elif segurando and ab > PINCA_ABRE:
                segurando, soltou = False, True
        elif segurando:
            segurando, soltou = False, True
        if segurando:
            gesto = None
            tensao = float(np.clip((y_pega - lm.landmark[9].y) * SENS_TENSAO + (agora - t_pega) * 0.08, 0, 1))
        elif soltou:
            encerrar("pinca", FOLGA_DROP_S)
            if tensao > 0.3:
                explosao, drop = 1.0, True
                dj_msg = "DROP!"
            tensao = 0.0
        explosao *= 0.9

        disparou, progresso = gatilho.atualizar(gesto if modo is None else None, agora)
        if disparou and agora < t_livre:      # acabou de sair de um movimento: nao dispara outro gesto
            disparou = None
        firme = gesto if (gesto and agora - gatilho.desde >= SEGURAR_S) else None

        # --- movimento da palma: circulos (scratch). Trocar faixa agora e apontar (gatilho), nao movimento ---
        swipe = None
        dx = dy = vel_x = reto = 0.0
        hist = [h for h in hist if agora - h[0] < max(SWIPE_JANELA, GIRO_JANELA_INICIO) + 0.1]
        if gesto == "aberta":
            t_aberta = agora
            aberta_desde = aberta_desde or agora
        elif gesto in OUTROS:
            t_outro = agora
        if firme in OUTROS or segurando or (not lm and agora - t_ult_mao > 0.3):
            aberta_desde = None   # so gesto firme zera: a rede as vezes "pisca" outro gesto por 1 quadro
        aberta_firme = aberta_desde is not None and agora - aberta_desde >= ABERTA_FIRME_S
        bloqueia = segurando or firme in OUTROS or gesto in OUTROS      # movimento so vale com a mao aberta
        if lm:
            px, py = lm.landmark[9].x * (4 / 3), lm.landmark[9].y
            hist.append((agora, lm.landmark[9].x, lm.landmark[9].y))
            t_ult_mao = agora
            giro_vps, giro_r = medir_circulo(hist, agora)
            giro_ini, r_ini = medir_circulo(hist, agora, GIRO_JANELA_INICIO, GIRO_INICIO)
            dx, dy, vel_x, reto = medir_swipe(hist, agora)
            em_linha = abs(dx) > 0.06 and reto > 0.9        # trajeto reto nunca e scratch
            if scr is None and not no_spotify and local.iniciado and livre("giro") and not bloqueia \
                    and aberta_firme and agora - t_aberta < 0.3 and agora - t_outro > 0.5 \
                    and abs(giro_ini) > GIRO_ZONA and not em_linha and agora - t_swipe > 1.2:
                modo = "giro"
                giro_r = r_ini
                pts = [h for h in hist if agora - h[0] < GIRO_JANELA_INICIO]
                cx = float(np.mean([h[1] for h in pts])) * (4 / 3)
                cy = float(np.mean([h[2] for h in pts]))
                scr = {"cx": cx, "cy": cy, "r": giro_r, "ang": math.atan2(py - cy, px - cx), "acum": 0.0,
                       "suave": 0.0, "t_mov": agora}
                m = local.motor
                m.tocando, m._modo_disco, m._disco = True, None, 1.0     # pegou o disco (mesmo pausado)
            elif scr is not None:
                dist = math.hypot(px - scr["cx"], py - scr["cy"])
                ang = math.atan2(py - scr["cy"], px - scr["cx"])
                dang = (ang - scr["ang"] + math.pi) % (2 * math.pi) - math.pi
                scr["ang"] = ang
                if dist > 0.012 and abs(dang) > SCR_TREMOR:   # perto do centro o angulo e instavel; tremor nao conta
                    scr["acum"] += dang
                    if abs(dang) > 0.05:
                        scr["t_mov"] = agora
                scr["suave"] += (scr["acum"] - scr["suave"]) * 0.6
                # o centro acompanha devagar se a mao for escorregando
                scr["cx"] += (px - scr["cx"]) * 0.02
                scr["cy"] += (py - scr["cy"]) * 0.02
                if agora - scr["t_mov"] > SCR_PARADO_S:      # durante o scratch a rede e ignorada
                    scr = None
                    encerrar("giro")
            if scr is not None:
                t_giro = agora
        else:
            giro_vps = 0.0
            if scr is not None and agora - t_ult_mao > 0.3:
                scr = None
                encerrar("giro")
        giro_ativo = scr is not None
        if disparou == "apontar_direita":
            swipe = "proxima"
        elif disparou == "apontar_esquerda":
            swipe = "anterior"
        if swipe:
            t_swipe, hist = agora, []

        # --- acoes ---
        try:
            if overlay is not None and modo in ("indicador", "paz"):
                arrasto = None
                encerrar(modo)
            if overlay is None:
                # arrastar: indicador = volume | paz = pitch (toque rapido na paz = pitch normal).
                # Comecou um, fica nele ate soltar: se a rede "piscar" o outro no meio, continua o mesmo.
                if gesto in ("indicador", "paz") and lm:
                    t_visto = agora
                if modo is None and firme in ("indicador", "paz") and livre(firme) \
                        and not (firme == "paz" and no_spotify):
                    modo = firme
                    ini = player.volume() if firme == "indicador" else v_de_pitch(pitch)
                    # [gesto, y inicial, valor inicial, t inicial, maior desvio, movimentos (t, y)]
                    arrasto = [firme, lm.landmark[8].y, ini, agora, 0.0, [(agora, lm.landmark[8].y)]]
                if modo in ("indicador", "paz"):
                    if gesto in ("indicador", "paz") and lm:
                        yd = lm.landmark[8].y
                        if abs(yd - arrasto[5][-1][1]) > PAROU_DIST:
                            arrasto[5].append((agora, yd))
                        arrasto[4] = max(arrasto[4], abs(yd - arrasto[1]))
                        aplicar_arrasto(modo, arrasto, yd)
                    elif agora - t_visto > SUMIU_S:
                        if modo == "paz" and agora - arrasto[3] < TOQUE_MAX_S and arrasto[4] < 0.03:
                            resetar_pitch()
                        else:
                            # o dedo voltou pro comeco logo antes de soltar? era so a volta: fica o valor da pausa
                            y_pausa = ponto_antes_da_volta(arrasto[5], arrasto[1], t_visto)
                            if y_pausa is not None:
                                aplicar_arrasto(modo, arrasto, y_pausa)
                                dj_msg = (f"Volume em {player.volume():.0%}" if modo == "indicador"
                                          else f"Pitch em {pitch:.2f}x") + " (ignorei a volta do dedo)"
                        arrasto = None
                        encerrar(modo)

                if disparou == "punho":
                    if no_spotify:
                        player.alternar()
                    else:
                        m = local.motor
                        if not local.iniciado:
                            local.alternar()
                        elif m.tocando and m._modo_disco != "parar":
                            m.tape_stop()
                        else:
                            m.tape_start()
                elif disparou == "joinha":
                    if not no_spotify:
                        dj_msg = "O DJ recomenda músicas do Spotify: aperte S para conectar."
                    elif dj_estado != "pensando":
                        dj_estado = "pensando"
                        perguntar_dj(slm.parecidas, player.info(), substituir=False)
                if swipe == "proxima":
                    player.proxima()
                elif swipe == "anterior":
                    player.anterior()
                if disparou == "paz" and no_spotify:
                    dj_msg = "Pitch e scratch precisam do áudio local (aperte S para desconectar o Spotify)."

            # scratch: a posicao da musica segue o angulo da mao (uma volta = SEG_VOLTA segundos)
            local.motor.scratch = scr["suave"] / (2 * math.pi) * SEG_VOLTA if scr else None
            if no_spotify:
                player.controle(0.0, 0.0, 0.0)
            else:
                local.controle(0.0, tensao, explosao)
            player.atualizar()
        except Exception as e:
            dj_msg = f"Erro: {type(e).__name__}: {str(e)[:60]}"
            print(dj_msg)
        if player.erro:
            dj_msg, player.erro = player.erro, ""
        if getattr(player, "aviso", ""):
            dj_msg, player.aviso = player.aviso, ""

        # --- visual ---
        palma_px = (int(lm.landmark[9].x * CAM_L), int(lm.landmark[9].y * CAM_A)) if lm else None
        pontas = [(int(lm.landmark[i].x * CAM_L), int(lm.landmark[i].y * CAM_A))
                  for i in (4, 8, 12, 16, 20)] if lm else None
        luzes.atualizar(pontas, palma_px, ouvido.batida(), drop)
        esp = ouvido.espectro()
        if visual["espectro"] and esp is not None and visual["qualidade"] > 0:
            frame = ui.espectro(frame, esp)
        frame = luzes.desenhar(frame, ouvido.grave, 0.0, tensao, visual["qualidade"])
        if lm and visual["pontos"]:
            det.desenhar(frame, lm)
        if palma_px and gesto and gesto != gatilho.travado and 0 < progresso < 1:
            cv2.ellipse(frame, palma_px, (48, 48), -90, 0, 360 * progresso, bgr(COR), 5, cv2.LINE_AA)
        if borda:
            for cor_t, esp_t in (((0, 0, 0), 5), ((0, 220, 255), 2)):
                cv2.putText(frame, "traga a mao mais para o centro", (CAM_L // 2 - 230, CAM_A - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, cor_t, esp_t, cv2.LINE_AA)
        if swipe:
            seta = "  >>" if swipe == "proxima" else "<<  "
            cv2.putText(frame, seta, (CAM_L // 2 - 90, CAM_A // 2), cv2.FONT_HERSHEY_DUPLEX, 3, bgr(COR), 6, cv2.LINE_AA)
        if scr and palma_px:
            c = (int(scr["cx"] * 0.75 * CAM_L), int(scr["cy"] * CAM_A))
            raio = max(30, int(math.dist(c, palma_px)))
            cv2.circle(frame, c, raio, (60, 60, 60), 10, cv2.LINE_AA)
            cv2.circle(frame, c, raio, bgr(COR_EFEITO), 3, cv2.LINE_AA)
            cv2.circle(frame, c, 6, bgr(COR_EFEITO), -1, cv2.LINE_AA)
            cv2.line(frame, c, palma_px, bgr(COR_EFEITO), 2, cv2.LINE_AA)
            cv2.putText(frame, "SCRATCH", (c[0] - 60, c[1] - raio - 14), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                        bgr(COR_EFEITO), 2, cv2.LINE_AA)
        if diag:
            linhas = [f"gesto: {gesto} ({conf:.0%})  firme: {firme}  fps: {fps:.0f}",
                      f"apontar={lado_ap or '-'}  trajeto dx={dx:+.2f}  reto={reto:.2f}",
                      f"circulo voltas/s={giro_vps:+.2f} (min {GIRO_ZONA})  raio={giro_r:.3f}  "
                      f"scratch={'%.2fs' % (scr['acum'] / 6.283 * SEG_VOLTA) if scr else '-'}",
                      f"pinca segurando={segurando} tensao={tensao:.2f}"]
            for n, s in enumerate(linhas):
                yy = BARRA_A + 30 + 28 * n
                cv2.putText(frame, s, (14, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, s, (14, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 1, cv2.LINE_AA)

        ativo = ("pinca" if segurando else "apontar" if swipe else "giro" if giro_ativo
                 else modo if modo in ("indicador", "paz") else firme)
        if swipe:
            t_swipe_vis = agora
        if ativo and ativo.startswith("apontar"):
            ativo = "apontar"
        if ativo is None and agora - t_swipe_vis < 0.6:
            ativo = "apontar"
        if not mini:
            colar(frame, barra_gestos(no_spotify, ativo), 0, 0)
        if ativo and palma_px:
            colar(frame, icone_bgra(ativo, 64), palma_px[0] + 60, palma_px[1] - 130)
        if mini:
            tela = mini_view(frame, player.info(), ativo, player.volume(), dj_estado, no_spotify,
                             hover=time.time() - mouse["t"] < 0.6)
        else:
            botoes_overlay = {}
            if overlay == "ajuda":
                frame = tela_ajuda(frame)
            elif overlay == "config":
                frame = tela_config(frame, visual, fps, botoes_overlay)
            botoes_painel = {}
            lateral = painel(no_spotify, player.info(), ativo, player.volume(), pitch, tensao,
                             player.proximas(40), dj_msg, dj_estado, digitando, pedido,
                             getattr(player, "limpando", False), botoes_painel)
            tela = np.hstack([frame, lateral])
        cv2.imshow(NOME, tela)

        # --- cliques ---
        while cliques:
            mx, my = cliques.pop(0)
            if mini:
                alternar_mini()
                continue
            if mx < CAM_L:
                if overlay == "config":
                    for chave, caixa in botoes_overlay.items():
                        if dentro(caixa, mx, my):
                            visual[chave[0]] = chave[1]
                            salvar_visual(visual)
                            break
                    else:
                        overlay = None
                elif overlay == "ajuda":
                    overlay = None
                continue
            for chave, caixa in botoes_painel.items():
                if dentro(caixa, mx, my, CAM_L):
                    chave = chave.removesuffix("_t")
                    if chave == "mini":
                        alternar_mini()
                    elif chave == "limpar":
                        limpar_fila()
                    elif chave == "spotify":
                        alternar_spotify()
                    elif chave == "tela":
                        tela_cheia = not tela_cheia
                        cv2.setWindowProperty(NOME, cv2.WND_PROP_FULLSCREEN,
                                              cv2.WINDOW_FULLSCREEN if tela_cheia else cv2.WINDOW_NORMAL)
                    else:
                        overlay = None if overlay == chave else chave
                    break

        # --- teclado ---
        k = cv2.waitKeyEx(1)
        if k == -1:
            continue
        if digitando:
            if k == 13:
                if pedido.strip():
                    dj_estado = "pensando"
                    perguntar_dj(slm.montar_fila, pedido.strip())
                digitando, pedido = False, ""
            elif k == 27:
                digitando, pedido = False, ""
            elif k == 8:
                pedido = pedido[:-1]
            elif 32 <= k <= 255 and len(pedido) < 160:
                pedido += chr(k)
            continue
        c = chr(k & 0xFF).lower() if k <= 255 else ""
        if k == 2424832:
            player.anterior()
        elif k == 2555904:
            player.proxima()
        elif k == 13:
            if no_spotify:
                digitando = True
            else:
                dj_msg = "O DJ recomenda músicas do Spotify: aperte S para conectar."

        elif k == 27:
            overlay = None
        elif c == "q":
            break
        elif c == "s":
            alternar_spotify()
        elif c == "h":
            overlay = None if overlay == "ajuda" else "ajuda"
        elif c == "c":
            overlay = None if overlay == "config" else "config"
        elif c == "m":
            alternar_mini()
        elif c == "r":
            resetar_pitch()
        elif c == "l":
            limpar_fila()
        elif c == "d":
            diag = not diag
        elif c == "f":
            tela_cheia = not tela_cheia
            cv2.setWindowProperty(NOME, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if tela_cheia else cv2.WINDOW_NORMAL)
        elif c and c in "+=-_":
            player.mudar_volume(0.05 if c in "+=" else -0.05)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
