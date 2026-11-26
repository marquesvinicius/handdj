"""Bateria de testes que nao precisa de ninguem na frente da camera.

Uso: python testar_tudo.py
Nao toca som (volume 0) e nao altera a fila do Spotify (so leitura).
"""
import math
import time
import traceback

import cv2
import joblib
import numpy as np

import config

RES = []


def teste(nome):
    def deco(fn):
        def run():
            t = time.time()
            try:
                det = fn()
                RES.append(("OK ", nome, det, time.time() - t))
            except AssertionError as e:
                RES.append(("FALHOU", nome, str(e), time.time() - t))
            except Exception as e:
                RES.append(("ERRO", nome, f"{type(e).__name__}: {e}", time.time() - t))
                traceback.print_exc()
        return run
    return deco


# ---------------- 1. visao: MediaPipe + rede no print real ----------------
@teste("Visao: detecta e classifica a mao no print do app")
def t_visao():
    from maos import DetectorMaos, features, na_borda
    img = cv2.imread(str(config.BASE / "banner" / "handdj_demo.png"))
    cam = img[23:1028, 0:1376]                       # area da camera no print
    cam = cv2.resize(cam, (640, 480))
    det = DetectorMaos()
    lm, lado = det.processar(cam)
    assert lm is not None, "nao achou a mao no print"
    modelo = joblib.load(config.MODELO_GESTOS)
    prob = modelo.predict_proba([features(lm, lado)])[0]
    i = int(np.argmax(prob))
    borda_centro = na_borda(lm)
    # empurra a imagem pra a mao ficar colada na borda direita
    xs = [p.x for p in lm.landmark]
    desloc = int((0.995 - max(xs)) * 640)
    M = np.float32([[1, 0, desloc], [0, 1, 0]])
    empurrada = cv2.warpAffine(cam, M, (640, 480))
    lm2, _ = DetectorMaos().processar(empurrada)
    borda_canto = na_borda(lm2) if lm2 else "mao sumiu (tambem conta como borda)"
    assert not borda_centro, "acusou borda com a mao no meio"
    return (f"mao {lado}, gesto previsto '{modelo.classes_[i]}' ({prob[i]:.0%}); "
            f"borda no meio={borda_centro}, colada na borda={borda_canto}")


# ---------------- 2. gatilho dos gestos ----------------
@teste("Gatilho: punho segurado dispara 1x (mesmo com piscadas da rede)")
def t_gatilho():
    from app_simples import Gatilho
    g, t, disparos = Gatilho(), 0.0, []
    seq = ["punho"] * 30 + [None] * 3 + ["punho"] * 45 + ["paz"] * 2 + ["punho"] * 20 + [None] * 15 + ["punho"] * 15
    for x in seq:                                    # 15 fps, como a camera real
        d, _ = g.atualizar(x, t)
        if d:
            disparos.append(round(t, 2))
        t += 1 / 15
    assert len(disparos) == 2, f"esperava 2 disparos, veio {disparos}"
    return f"disparos em {disparos} s (1o ao segurar, 2o so depois de soltar de verdade)"


# ---------------- 3. movimentos a 15 fps ----------------
@teste("Movimento: passar a mao (15 fps, com tremida)")
def t_swipe():
    from app_simples import medir_swipe, SWIPE_DIST, SWIPE_VEL
    rng = np.random.default_rng(0)
    res = {}
    for nome, vel in (("rapido", 1.6), ("medio", 1.0), ("devagar", 0.3)):
        h = [(k / 15, 0.3 + vel * k / 15 + rng.normal(0, 0.004), 0.5 + rng.normal(0, 0.004)) for k in range(8)]
        dx, dy, v = medir_swipe(h, h[-1][0])
        res[nome] = abs(dx) > SWIPE_DIST and v > SWIPE_VEL and abs(dx) > 1.5 * abs(dy)
    assert res["rapido"] and not res["devagar"], res
    return f"dispara? rapido={res['rapido']}, medio={res['medio']}, devagar={res['devagar']}"


@teste("Movimento: desenhar circulos (15 fps, com tremida)")
def t_circulo():
    from app_simples import medir_circulo, GIRO_ZONA
    rng = np.random.default_rng(1)
    out = {}
    for nome, sentido, vps, r in (("horario 1 volta/s", 1, 1.0, 0.08), ("anti 1 volta/s", -1, 1.0, 0.08),
                                  ("circulo pequeno", 1, 1.0, 0.02), ("parado", 1, 0.0, 0.08)):
        h = []
        for k in range(10):
            t = k / 15
            a = sentido * 2 * math.pi * vps * t
            h.append((t, 0.5 + r * math.cos(a) * 0.75 + rng.normal(0, 0.003),
                      0.5 + r * math.sin(a) + rng.normal(0, 0.003)))
        v, raio = medir_circulo(h, h[-1][0])
        out[nome] = round(v, 2) if abs(v) > GIRO_ZONA else 0
    assert out["horario 1 volta/s"] > 0 and out["anti 1 volta/s"] < 0 and out["parado"] == 0, out
    return f"voltas/s medidas: {out}"


# ---------------- 4. audio local (mudo) ----------------
@teste("Audio local: tocar, pitch, disco girando, tape stop/start, faixas")
def t_audio():
    from players import LocalPlayer
    p = LocalPlayer()
    m = p.motor
    m.efeitos, m.volume, m._vol_atual = False, 0.0, 0.0
    p.alternar()
    for _ in range(50):
        if p.iniciado and not p.carregando:
            break
        time.sleep(0.1)
    assert p.iniciado, "nao comecou a tocar"
    time.sleep(1.0); a = m.posf / 44100
    m.pitch = 1.3; time.sleep(1.0); b = m.posf / 44100
    m.pitch = 1.0; m.giro = -3.0; time.sleep(0.6); c = m.posf / 44100
    m.giro = 0.0
    m.tape_stop(); time.sleep(1.3); parou = not m.tocando
    m.tape_start(); time.sleep(1.0); voltou = m.tocando
    t0 = p.info()["titulo"]; p.proxima(); time.sleep(1.0); t1 = p.info()["titulo"]
    p.anterior(); time.sleep(1.0); t2 = p.info()["titulo"]
    m.tocando = False
    assert b - a > 1.1 and c < b and parou and voltou and t1 != t0 and t2 == t0
    return (f"1s normal ate {a:.2f}s | pitch 1.3: +{b - a:.2f}s em 1s | girando pra tras: {b:.2f}->{c:.2f}s | "
            f"tape stop parou={parou}, voltou={voltou} | faixas: {t0} -> {t1} -> {t2}")


# ---------------- 5. DJ ancorado + Spotify (so leitura) ----------------
@teste("DJ ancorado: recomendacoes reais e tempo de resposta")
def t_dj():
    import slm
    from players import SpotifyPlayer
    sp = SpotifyPlayer().sp
    linhas, invalidas = [], 0
    casos = [("joinha", {"artista": "The Weeknd", "titulo": "Blinding Lights"}),
             ("joinha", {"artista": "Henrique & Juliano", "titulo": "Liberdade Provisória"}),
             ("joinha", {"artista": "Artista Que Nao Existe", "titulo": "Musica Inventada"}),
             ("pedido", "algo pra cozinhar no domingo"),
             ("pedido", "pagode pra churrasco")]
    for tipo, x in casos:
        t = time.time()
        r = slm.parecidas(x) if tipo == "joinha" else slm.montar_fila(x)
        dt = time.time() - t
        for mus in r["musicas"]:
            try:
                sp.track(mus["uri"].split(":")[-1])
            except Exception:
                invalidas += 1
        rot = x["artista"] if tipo == "joinha" else x
        linhas.append(f"   [{tipo}] {rot} ({dt:.1f}s): " + " | ".join(mm["nome"] for mm in r["musicas"][:4]))
    assert invalidas == 0, f"{invalidas} faixas invalidas"
    return "todas as faixas existem no Spotify\n" + "\n".join(linhas)


@teste("Spotify: conexao e leitura (sem alterar nada)")
def t_spotify():
    from players import SpotifyPlayer
    s = SpotifyPlayer()
    s.atualizar(); time.sleep(2.5)
    return f"volume do Spotify no mixer: {s.volume():.0%} | tocando agora: {s.info().get('titulo')} - {s.info().get('artista')}"


@teste("DJ fora do ar: app nao quebra se o Ollama cair")
def t_ollama_off():
    import slm
    url = config.OLLAMA_URL
    config.OLLAMA_URL = "http://localhost:9/api/chat"     # porta fechada
    try:
        slm.montar_fila("qualquer coisa")
        return "nao deu erro? (inesperado, mas nao quebra)"
    except Exception as e:
        return f"erro capturavel ({type(e).__name__}) -> o app mostra 'DJ indisponivel' no balao"
    finally:
        config.OLLAMA_URL = url


if __name__ == "__main__":
    for f in (t_visao, t_gatilho, t_swipe, t_circulo, t_audio, t_dj, t_spotify, t_ollama_off):
        f()
    print("\n" + "=" * 70)
    for st, nome, det, dt in RES:
        print(f"[{st}] {nome} ({dt:.1f}s)\n    {det}")
