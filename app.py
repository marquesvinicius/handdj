"""DJ de Mao - app principal (modo maestro).

Uso: python app.py
  movimento    -> ENERGIA: quanto mais rapido/bruto o traco, mais grave, brilho e distorcao
                  tranco seco = GOLPE (porrada de grave)
  👌 pinca      -> "pega" a musica; a direcao do movimento escolhe o efeito:
                  sobe = TENSAO (soltou = DROP) | desce = AFUNDAR | lado = FILTRO | chacoalha = STUTTER
  ☝️ indicador  -> arrastar pra cima/baixo = VOLUME
  setas <- ->  -> anterior / proxima;  + / - -> volume
  ✊ punho      -> play / pause
  ✌️ paz        -> proxima
  👍 joinha     -> o DJ (SLM) poe na fila musicas parecidas com a atual
  Enter         -> pedido livre para o DJ (Enter envia, Esc cancela)
  F tela cheia | V mostra/esconde o painel | Q sair
"""
import math
import queue
import threading
import time

import cv2
import joblib
import numpy as np

import config
import festa
import slm
import ui
from maos import DetectorMaos, abrir_camera, features
from players import criar_player

JANELA = "DJ de Mao"


def pinca_abertura(lm):
    """Distancia polegar-indicador dividida pelo tamanho da mao (independe da distancia da camera)."""
    p = lm.landmark
    d = math.dist((p[4].x, p[4].y), (p[8].x, p[8].y))
    tamanho = math.dist((p[0].x, p[0].y), (p[9].x, p[9].y))
    # 👌 sinal de OK: o dedo medio precisa estar esticado (evita confundir com o punho)
    medio = math.dist((p[0].x, p[0].y), (p[12].x, p[12].y)) / max(tamanho, 1e-6)
    return d / max(tamanho, 1e-6) if medio > 1.5 else 9.9


def chacoalhando(hist):
    """3+ inversoes de direcao no eixo x em 0,7 s, com amplitude minima = chacoalho."""
    if len(hist) < 6:
        return False
    xs = np.array([x for _, x in hist])
    v = np.diff(xs)
    v = v[np.abs(v) > 0.008]
    return len(v) > 3 and int(np.sum(np.diff(np.sign(v)) != 0)) >= 3 and np.ptp(xs) > 0.05
CAM_L, CAM_A = 960, 720


def main():
    player = criar_player()
    modelo = joblib.load(config.MODELO_GESTOS)
    det = DetectorMaos()
    cap = abrir_camera(config.CAMERA)
    efeitos = festa.Festa()
    ouvido = festa.OuvidoSistema()   # escuta o som do PC para as luzes reagirem a musica
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(JANELA, CAM_L + ui.LARG_PAINEL, CAM_A)

    respostas = queue.Queue()

    def perguntar_dj(funcao, *args, substituir=True):
        def run():
            try:
                resp = funcao(*args, player.catalogo)
                fila = player.definir_fila(resp.get("musicas", []), substituir=substituir)
                com = resp.get("comentario", "") or "Pronto!"
                if fila and not substituir:
                    com += f"  (+{len(fila)} na fila)"
                respostas.put((com if fila else "Nao achei musicas pra isso, tenta outro pedido.", fila))
            except Exception as e:
                respostas.put((f"DJ indisponivel: o Ollama esta rodando? ({type(e).__name__})", []))
        threading.Thread(target=run, daemon=True).start()

    ultimo, repeticoes = None, 0
    disparado, fora, t_acao = None, 0, 0.0
    energia, tensao, explosao, t_golpe = 0.0, 0.0, 0.0, 0.0
    segurando, x_pega, y_pega, t_ant = False, 0.0, 0.0, time.time()
    modo_pinca = None                   # "tensao" | "afundar" | "filtro" | "stutter"
    afundar, filtro_dj = 0.0, 0.0
    hist_x = []                         # (t, x) para detectar chacoalho
    vol_pega = None                     # (y inicial, volume inicial) do arrasto com o indicador
    MODOS = {"tensao": "sobe: tensão", "afundar": "desce: afundar", "filtro": "lado: filtro",
             "stutter": "chacoalha: stutter"}
    rastro_vel = None       # posicao anterior da ponta do indicador
    vel_ant = 0.0
    digitando, pedido = False, ""
    dj_msg, dj_estado = "", ""
    mostrar_painel, tela_cheia = True, False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(cv2.flip(frame, 1), (CAM_L, CAM_A))
        agora = time.time()

        if not respostas.empty():
            dj_msg, fila = respostas.get()
            dj_estado = ""
            print(f"\n[DJ] {dj_msg}\n[Fila] " + (" | ".join(fila) if fila else "-"))

        # --- gesto (rede neural) ---
        lm, lado = det.processar(frame)
        gesto = None
        if lm:
            prob = modelo.predict_proba([features(lm, lado)])[0]
            i = int(np.argmax(prob))
            if prob[i] >= config.CONFIANCA_MIN:
                gesto = modelo.classes_[i]
        repeticoes = repeticoes + 1 if gesto and gesto == ultimo else 1
        ultimo = gesto
        estavel = gesto if gesto and repeticoes >= config.FRAMES_ESTAVEIS else None

        fora = fora + 1 if gesto != disparado else 0
        if fora > 8:
            disparado = None

        # --- pinca: "pega" a musica; a primeira direcao do movimento trava o efeito ---
        palma = (lm.landmark[9].x, lm.landmark[9].y) if lm else None
        soltou = explodiu = golpe = False
        if lm:
            abertura = pinca_abertura(lm)
            if not segurando and abertura < config.PINCA_FECHA:
                segurando, x_pega, y_pega, modo_pinca, hist_x = True, palma[0], palma[1], None, []
            elif segurando and abertura > config.PINCA_ABRE:
                segurando, soltou = False, True
        elif segurando:
            segurando, soltou = False, True

        if segurando:
            gesto = estavel = "pinca"            # enquanto segura, ignora os outros gestos
            dx, dy = palma[0] - x_pega, y_pega - palma[1]          # dy > 0 = subiu
            hist_x = [(t, x) for t, x in hist_x if agora - t < 0.7] + [(agora, palma[0])]
            if modo_pinca in (None, "filtro") and chacoalhando(hist_x):
                modo_pinca, filtro_dj = "stutter", 0.0
            if modo_pinca is None and max(abs(dx), abs(dy)) > config.PINCA_TRAVA:
                if abs(dy) >= abs(dx):
                    modo_pinca = "tensao" if dy > 0 else "afundar"
                else:
                    modo_pinca = "filtro"
            if modo_pinca == "tensao":
                tensao = float(np.clip(dy * config.SENS_TENSAO, 0, 1))
            elif modo_pinca == "afundar":
                afundar = float(np.clip(-dy * config.SENS_TENSAO, 0, 1))
            elif modo_pinca == "filtro":
                filtro_dj = float(np.clip(dx * config.SENS_TENSAO, -1, 1))
        elif soltou:
            if modo_pinca == "tensao" and tensao > 0.3:
                explosao, explodiu = 1.0, True   # DROP
            tensao, afundar, filtro_dj, modo_pinca = 0.0, 0.0, 0.0, None

        # --- indicador apontado + arrastar = volume ---
        if estavel == "indicador" and palma:
            if vol_pega is None:
                vol_pega = (palma[1], player.volume())
            player.definir_volume(vol_pega[1] + (vol_pega[0] - palma[1]) * config.SENS_VOLUME)
        elif gesto != "indicador":
            vol_pega = None

        # --- energia = velocidade do traco (ponta do indicador) ---
        dt = max(agora - t_ant, 1e-3)
        t_ant = agora
        dedo = (lm.landmark[8].x, lm.landmark[8].y) if lm else None
        vel = math.dist(dedo, rastro_vel) / dt if dedo and rastro_vel else 0.0
        rastro_vel = dedo
        alvo = float(np.clip((vel - config.VEL_MIN) / config.VEL_MAX, 0, 1))
        if segurando or vol_pega is not None:
            alvo = 0.0                           # arrastar efeito/volume nao conta como energia
        energia = max(alvo, energia * 0.92)      # sobe na hora, cai devagar
        # golpe: aceleracao brusca (tranco), fora da pinca
        if (not segurando and vel - vel_ant > config.TRANCO and agora - t_golpe > 0.35
                and not explodiu):
            explosao, t_golpe, golpe = max(explosao, 0.55), agora, True
        vel_ant = vel
        explosao *= 0.9

        # --- acoes (cada gesto dispara uma vez) ---
        try:
            player.controle(energia, tensao, explosao, afundar, filtro_dj, modo_pinca == "stutter")
            acoes = {
                "punho": player.alternar,
                "paz": player.proxima,
                "joinha": lambda: perguntar_dj(slm.parecidas, player.info(), substituir=False),
            }
            if estavel in acoes and estavel != disparado and agora - t_acao > config.COOLDOWN_S:
                if estavel == "joinha":
                    if dj_estado == "pensando":
                        estavel = None
                    else:
                        dj_estado = "pensando"
                if estavel:
                    acoes[estavel]()
                    disparado, t_acao = estavel, agora
            player.atualizar()
        except Exception as e:  # nada derruba a demo
            dj_msg = f"Erro: {type(e).__name__}: {str(e)[:60]}"
            print(dj_msg)
        if player.erro:
            dj_msg, player.erro = player.erro, ""

        # --- visual (modo festa) ---
        pontas = [(int(lm.landmark[i].x * CAM_L), int(lm.landmark[i].y * CAM_A))
                  for i in (4, 8, 12, 16, 20)] if lm else None
        ponto = (int(palma[0] * CAM_L), int(palma[1] * CAM_A)) if palma else None
        efeitos.atualizar(pontas, ponto, ouvido.batida(), explodiu, golpe)
        esp = ouvido.espectro()
        if esp is None:
            esp = player.espectro()
        if esp is not None:
            frame = ui.espectro(frame, esp)
        frame = efeitos.desenhar(frame, ouvido.grave, energia, tensao)
        if lm:
            det.desenhar(frame, lm)

        if mostrar_painel:
            if segurando:
                destaque = f"pinca:{modo_pinca}" if modo_pinca else "pinca"
                valor = {"tensao": tensao, "afundar": afundar, "filtro": abs(filtro_dj),
                         "stutter": 1.0}.get(modo_pinca, 0.0)
                rotulo = MODOS.get(modo_pinca, "mova pra escolher")
            elif vol_pega is not None:
                destaque, valor, rotulo = "indicador", player.volume(), f"volume {player.volume():.0%}"
            else:
                destaque, valor, rotulo = estavel, 0.0, ""
            lateral = ui.painel(player.info(), destaque, energia, valor, rotulo, explosao, dj_msg, dj_estado,
                                digitando, pedido, config.MODO, CAM_A)
            tela = np.hstack([frame, lateral])
        else:
            tela = frame
        cv2.imshow(JANELA, tela)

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
            elif 32 <= k <= 255 and len(pedido) < 80:
                pedido += chr(k)
        else:
            c = chr(k & 0xFF).lower() if k <= 255 else ""
            if k == 2424832:                      # seta esquerda
                player.anterior()
            elif k == 2555904:                    # seta direita
                player.proxima()
            elif k == 13:
                digitando = True
            elif c == "q":
                break
            elif c and c in "+=-_":
                v = player.mudar_volume(0.05 if c in "+=" else -0.05)
                dj_msg = f"Volume {v:.0%}"
            elif c == "v":
                mostrar_painel = not mostrar_painel
                cv2.resizeWindow(JANELA, CAM_L + (ui.LARG_PAINEL if mostrar_painel else 0), CAM_A)
            elif c == "f":
                tela_cheia = not tela_cheia
                cv2.setWindowProperty(JANELA, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if tela_cheia else cv2.WINDOW_NORMAL)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
