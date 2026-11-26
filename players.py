"""Players com a mesma interface: o app nao sabe se e local ou Spotify."""
import json
import threading
import time

import numpy as np

import config


class LocalPlayer:
    """Toca a pasta local com o motor de audio proprio. Offline e com maestro completo."""

    tem_audio = True   # dinamica mexe em volume + brilho + grave

    def __init__(self):
        from audio import MotorAudio
        self.motor = MotorAudio()
        self.catalogo = self._montar_catalogo()
        self.fila = [m["id"] for m in self.catalogo]
        self.pos = 0
        self.iniciado = False
        self.carregando = False
        self.erro = ""
        self._lock = threading.Lock()

    @staticmethod
    def _montar_catalogo():
        """musicas.json (com descricao do clima) + qualquer audio novo jogado na pasta mp3-musics.

        Para montar a playlist local basta colocar os arquivos na pasta. A descricao em musicas.json
        e opcional: ela so ajuda o DJ (SLM) a escolher melhor quando voce faz um pedido em texto.
        """
        try:
            cat = json.loads(config.CATALOGO.read_text(encoding="utf-8"))
        except Exception:
            cat = []
        conhecidos = {m["arquivo"].lower() for m in cat}
        cat = [m for m in cat if (config.PASTA_MUSICAS / m["arquivo"]).exists()]
        prox = max([m["id"] for m in cat], default=0) + 1
        for f in sorted(config.PASTA_MUSICAS.glob("*")):
            if f.suffix.lower() in (".mp3", ".m4a", ".wav", ".flac", ".ogg") and f.name.lower() not in conhecidos:
                cat.append({"id": prox, "titulo": f.stem, "arquivo": f.name, "descricao": ""})
                prox += 1
        return cat

    def _musica(self, mid):
        return next(m for m in self.catalogo if m["id"] == mid)

    def proximas(self, n=5):
        """Musicas que vem depois da atual na fila (para mostrar na tela)."""
        if not self.fila:
            return []
        ini = self.pos + 1 if self.iniciado else self.pos
        return [self._musica(self.fila[(ini + k) % len(self.fila)])["titulo"]
                for k in range(min(n, len(self.fila) - (1 if self.iniciado else 0)))]

    def _carregar(self):
        """Decodifica em segundo plano; se um arquivo falhar, pula para o proximo."""
        from audio import decodificar

        def trabalho():
            with self._lock:
                self.carregando = True
                for _ in range(len(self.fila)):
                    m = self._musica(self.fila[self.pos])
                    try:
                        self.motor.carregar(decodificar(config.PASTA_MUSICAS / m["arquivo"]))
                        self.motor.tocando = True
                        self.iniciado = True
                        break
                    except Exception as e:
                        self.erro = f"Pulei {m['titulo']} ({type(e).__name__})"
                        self.pos = (self.pos + 1) % len(self.fila)
                self.carregando = False
        threading.Thread(target=trabalho, daemon=True).start()

    @property
    def pausado(self):
        return not self.motor.tocando

    def alternar(self):
        if not self.iniciado:
            if not self.carregando:
                self._carregar()
        else:
            self.motor.tocando = not self.motor.tocando

    def proxima(self):
        self.pos = (self.pos + 1) % len(self.fila)
        self._carregar()

    def anterior(self):
        self.pos = (self.pos - 1) % len(self.fila)
        self._carregar()

    volume_externo = None

    def controle(self, energia, tensao, explosao, afundar=0.0, filtro=0.0, stutter=False):
        m = self.motor
        m.energia, m.tensao, m.explosao = energia, tensao, explosao
        m.afundar, m.filtro_dj, m.stutter = afundar, filtro, stutter

    def volume(self):
        return self.motor.volume

    def definir_volume(self, v):
        self.motor.volume = float(np.clip(v, 0, 1))
        return self.motor.volume

    def mudar_volume(self, delta):
        return self.definir_volume(self.motor.volume + delta)

    def nivel(self):
        return self.motor.nivel

    def espectro(self):
        return self.motor.espectro()

    def info(self):
        if not self.iniciado:
            return {"titulo": "Nada tocando", "artista": "feche a mão (punho) para começar",
                    "capa": None, "pausado": True}
        m = self._musica(self.fila[self.pos])
        artista, _, titulo = m["titulo"].partition(" - ")
        return {"titulo": titulo or artista, "artista": artista if titulo else "",
                "capa": None, "pausado": self.pausado or self.carregando, "id": m["id"],
                "descricao": m["descricao"]}

    def definir_fila(self, ids, substituir=True):
        ids = [i for i in ids if any(m["id"] == i for m in self.catalogo)]
        if not ids:
            return []
        if substituir or not self.iniciado:
            self.fila, self.pos = ids, 0
            self._carregar()
        else:  # mantem a musica atual tocando e coloca as novas depois dela
            atual = self.fila[self.pos]
            self.fila, self.pos = [atual] + [i for i in ids if i != atual], 0
        return [self._musica(i)["titulo"] for i in ids]

    def atualizar(self):
        """Chamar a cada frame: passa para a proxima quando a musica acaba."""
        if self.motor.fim and not self.carregando:
            self.motor.fim = False
            self.proxima()


class SpotifyPlayer:
    """Controla o Spotify aberto no PC.

    Tudo que precisa ser instantaneo e LOCAL (sem internet, sem limite de requisicoes):
      - volume: mixer do Windows, so no processo Spotify.exe (pycaw)
      - play/pause/proxima/anterior: teclas de midia do teclado
    A Web API (Premium) so e usada para ler a musica atual e para o DJ por musicas na fila.
    """

    tem_audio = False

    def __init__(self):
        import spotipy
        from spotipy.oauth2 import SpotifyOAuth
        self.sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
            client_id=config.SPOTIFY_CLIENT_ID,
            client_secret=config.SPOTIFY_CLIENT_SECRET,
            redirect_uri=config.SPOTIFY_REDIRECT_URI,
            scope="user-modify-playback-state user-read-playback-state",
            open_browser=True),
            retries=0, status_retries=0, requests_timeout=5)   # sem tempestade de retries
        self.catalogo = None
        self.erro = ""
        self._info = {"titulo": "Spotify", "artista": "abra o app e toque algo", "capa": None, "pausado": True}
        self._tocando = False
        self._sessao = None
        self._t_sessao = 0.0
        self._ultimo_status = 0.0
        self._fila = []
        self.recentes = []           # URIs ja recomendadas (para nao repetir)
        self.mudo = False            # True enquanto limpa a fila (o controle() aplica no mixer)
        self.limpando = False
        vol = self._ler_volume()
        self._base = vol / 100 if vol is not None else 0.8

    # ---------- local: mixer do Windows ----------
    def _volume_spotify(self):
        """ISimpleAudioVolume da sessao de audio do Spotify.exe (procura de novo a cada 3 s se sumir)."""
        if self._sessao is None and time.time() - self._t_sessao > 3:
            self._t_sessao = time.time()
            try:
                from pycaw.pycaw import AudioUtilities
                for s in AudioUtilities.GetAllSessions():
                    if s.Process and s.Process.name().lower() == "spotify.exe":
                        self._sessao = s.SimpleAudioVolume
                        break
            except Exception:
                self._sessao = None
        return self._sessao

    def _ler_volume(self):
        v = self._volume_spotify()
        try:
            return int(round(v.GetMasterVolume() * 100)) if v else None
        except Exception:
            self._sessao = None
            return None

    def controle(self, energia, tensao, explosao, afundar=0.0, filtro=0.0, stutter=False):
        """Spotify so permite volume: a tensao abaixa, o drop da um soco."""
        v = self._volume_spotify()
        if v is None or self._base is None:
            return
        try:
            if bool(v.GetMute()) != self.mudo:
                v.SetMute(1 if self.mudo else 0, None)
            v.SetMasterVolume(float(np.clip(self._base * (1 - 0.4 * tensao) + 0.45 * explosao, 0, 1)), None)
        except Exception:
            self._sessao = None

    def volume(self):
        return self._base if self._base is not None else 0.8

    def definir_volume(self, v):
        self._base = float(np.clip(v, 0, 1))
        return self._base

    def mudar_volume(self, delta):
        return self.definir_volume(self.volume() + delta)

    # ---------- local: teclas de midia ----------
    @staticmethod
    def _tecla(vk):
        import ctypes
        u = ctypes.windll.user32
        u.keybd_event(vk, 0, 1, 0)        # KEYEVENTF_EXTENDEDKEY
        u.keybd_event(vk, 0, 1 | 2, 0)    # + KEYEVENTF_KEYUP

    @property
    def pausado(self):
        return not self._tocando

    def alternar(self):
        self._tecla(0xB3)                  # VK_MEDIA_PLAY_PAUSE
        self._tocando = not self._tocando
        self._info["pausado"] = not self._tocando

    def proxima(self):
        self._tecla(0xB0)                  # VK_MEDIA_NEXT_TRACK
        self._ultimo_status = time.time() - 2.0   # atualiza a capa logo

    def anterior(self):
        self._tecla(0xB1)                  # VK_MEDIA_PREV_TRACK
        self._ultimo_status = time.time() - 2.0

    def nivel(self):
        return 0.0

    def espectro(self):
        return None

    def info(self):
        return self._info

    # ---------- Web API: so o que nao da pra fazer local ----------
    def _bg(self, fn, *a, **kw):
        def run():
            try:
                fn(*a, **kw)
            except Exception as e:  # rede ruim nao derruba o app: mostra uma mensagem amigavel
                self.erro = self._traduzir(e)
                print("[Spotify]", str(e)[:120])
        threading.Thread(target=run, daemon=True).start()

    @staticmethod
    def _traduzir(e):
        s = str(e)
        if "NO_ACTIVE_DEVICE" in s or "404" in s:
            return "Spotify: abra o app no PC e de play em qualquer musica."
        if "429" in s:
            return "Spotify: muitas requisicoes, espera uns segundos."
        if "timed out" in s or "Connection" in s:
            return "Spotify: internet instavel (gestos e volume continuam funcionando)."
        return f"Spotify: {s[:60]}"

    def definir_fila(self, musicas, substituir=True):
        """musicas: lista de {"artista", "titulo"} vinda do SLM."""
        uris, achadas = [], []
        for m in musicas:
            if not isinstance(m, dict):
                continue
            if m.get("uri"):                       # faixa real vinda da base: vai direto, sem busca
                uris.append(m["uri"])
                achadas.append(m.get("nome", m["uri"]))
                continue
            artista, titulo = m.get("artista", ""), m.get("titulo", "")
            r = []
            if titulo:
                r = self.sp.search(q=f"track:{titulo} artist:{artista}", type="track", limit=1)["tracks"]["items"]
            if not r and artista:  # titulo inventado ou vazio: pega uma musica real do artista
                r = self.sp.search(q=f"artist:{artista}", type="track", limit=1)["tracks"]["items"]
            if r and r[0]["uri"] not in uris:
                uris.append(r[0]["uri"])
                achadas.append(f"{r[0]['artists'][0]['name']} - {r[0]['name']}")
        if uris:
            self.recentes = (self.recentes + uris)[-200:]
            if substituir:
                lista, pos = uris, 0
            else:
                # recomeco a reproducao com [atual + recomendadas] no mesmo ponto: elas tocam logo depois
                s = self.sp.current_playback()
                if s and s.get("item") and s["item"].get("uri"):
                    lista, pos = [s["item"]["uri"]] + uris, int(s.get("progress_ms") or 0)
                else:
                    lista, pos = uris, 0
            self.sp.start_playback(uris=lista, position_ms=pos)
            self._tocando = True
            # musicas que ficaram na fila do Spotify (de antes) tocariam ANTES das recomendadas: tira elas
            self._limpar_sobras(lista, pos, esperado=lista[1] if len(lista) > 1 else None)
        return achadas

    def _limpar_sobras(self, lista, pos, esperado=None):
        """A API nao tem "limpar fila". Truque: com o Spotify mudo, pula as musicas que estao na frente
        (cada "proxima" consome uma da fila) e depois volta para a lista certa no mesmo ponto."""
        self.limpando = True
        try:
            for _ in range(2):
                time.sleep(0.8)
                uris = [x["uri"] for x in (self.sp.queue().get("queue") or []) if x and x.get("uri")]
                k = uris.index(esperado) if esperado in uris else len(uris)
                k = min(k, 30)
                if k == 0:
                    return 0
                self.mudo = True
                time.sleep(0.3)
                for _ in range(k):
                    self.sp.next_track()
                    time.sleep(0.15)
                self.sp.start_playback(uris=lista, position_ms=pos)
                if esperado is None or esperado not in uris:
                    break
        finally:
            time.sleep(0.6)
            self.mudo = False
            self.limpando = False
            self._ultimo_status = 0.0
        return k

    def limpar_fila(self):
        """Botao "Limpar": fica so a musica atual (continua do mesmo ponto)."""
        def run():
            s = self.sp.current_playback()
            if not (s and s.get("item")):
                return
            lista, pos = [s["item"]["uri"]], int(s.get("progress_ms") or 0)
            self.sp.start_playback(uris=lista, position_ms=pos)
            self._limpar_sobras(lista, pos)
            self._fila = []
        self._bg(run)

    def atualizar(self):
        if time.time() - self._ultimo_status > 4:
            self._ultimo_status = time.time()

            def st():
                s = self.sp.current_playback()
                if s and s.get("item"):
                    it = s["item"]
                    self._tocando = bool(s.get("is_playing"))
                    imgs = (it.get("album") or {}).get("images") or []
                    self._info = {"id": it.get("id"), "titulo": it["name"],
                                  "artista": ", ".join(a["name"] for a in it["artists"]),
                                  "capa": imgs[0]["url"] if imgs else None,
                                  "pausado": not self._tocando}
                q = self.sp.queue()
                self._fila = [f'{x["artists"][0]["name"]} - {x["name"]}' for x in (q.get("queue") or [])
                              if x and x.get("artists")]
            self._bg(st)

    def proximas(self, n=5):
        return self._fila[:n]

    def enriquecer(self, info):
        """Pistas de genero para o DJ: nomes de playlists publicas onde a musica aparece.
        (A API em Development Mode nao informa mais o genero do artista nem o conteudo das playlists.)"""
        info = dict(info)
        try:                                  # le a musica atual na hora (o status da tela pode estar atrasado)
            s = self.sp.current_playback()
            if s and s.get("item"):
                it = s["item"]
                info.update({"id": it.get("id"), "titulo": it["name"],
                             "artista": ", ".join(a["name"] for a in it["artists"])})
        except Exception:
            pass
        info["evitar"] = list(self.recentes)
        try:
            q = f'{info.get("artista", "").split(",")[0]} {info.get("titulo", "")}'
            itens = self.sp.search(q=q, type="playlist", limit=10)["playlists"]["items"]
            info["playlists"] = [x["name"] for x in itens if x and x.get("name")]
        except Exception:
            info["playlists"] = []
        return info


def criar_player():
    return SpotifyPlayer() if config.MODO == "spotify" else LocalPlayer()
