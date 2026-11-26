"""Players com a mesma interface: o app nao sabe se e local ou Spotify."""
import json
import threading
import time

import numpy as np

import config

ARQ_FILA_DJ = config.BASE / "dados" / "dj_fila.json"   # o que o DJ pos na fila (sobrevive a reiniciar o app)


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
        self._nossas = self._ler_nossas()   # URIs que o DJ pos na fila do usuario (add_to_queue)
        self.aviso = ""              # mensagem curta para o painel (ex.: resultado do Limpar)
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
        """musicas: lista de {"artista", "titulo"} vinda do SLM (ou {"uri"} da base).
        substituir=True  (pedido ao DJ): toca a lista nova agora.
        substituir=False (joinha): poe as musicas logo depois da atual, sem reiniciar nem tirar da pausa."""
        uris, achadas = [], []
        for m in musicas:
            if not isinstance(m, dict):
                continue
            if m.get("uri"):                       # faixa real vinda da base: vai direto, sem busca
                if m["uri"] not in uris:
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
        if not uris:
            return achadas
        self.recentes = (self.recentes + uris)[-200:]
        s = self._estado()
        k = self._sobras()
        if substituir or not s:
            if k:
                self._pular_e_voltar(k, s, tocar=uris)
            else:
                self.sp.start_playback(uris=uris)
            self._tocando = True
        else:
            # a fila do usuario toca antes da playlist: add_to_queue ja poe as novas logo depois da atual.
            # So se houver recomendacoes antigas nossas na frente e que elas saem antes (as novas tocam primeiro).
            if k:
                self._pular_e_voltar(k, s)
            for u in uris:
                self.sp.add_to_queue(u)
            self._guardar_nossas((self._nossas + uris)[-100:])
        self._ultimo_status = 0.0
        return achadas

    @staticmethod
    def _ler_nossas():
        try:
            return [u for u in json.loads(ARQ_FILA_DJ.read_text(encoding="utf-8")) if isinstance(u, str)][-100:]
        except Exception:
            return []

    def _guardar_nossas(self, uris):
        """Guarda em arquivo para o Limpar reconhecer as musicas do DJ mesmo depois de reiniciar o app."""
        self._nossas = list(uris)
        try:
            ARQ_FILA_DJ.parent.mkdir(parents=True, exist_ok=True)
            ARQ_FILA_DJ.write_text(json.dumps(self._nossas), encoding="utf-8")
        except Exception:
            pass

    def _estado(self):
        """Musica atual + quando foi lida (para voltar no ponto certo)."""
        s = self.sp.current_playback()
        if s and s.get("item") and s["item"].get("uri"):
            s["_lido"] = time.time()
            return s
        return None

    def _sobras(self):
        """Quantas musicas da frente da fila precisam sair. So conta o que e certeza:
        recomendacoes nossas antigas e o que estiver ANTES delas (a fila do usuario toca antes da playlist,
        entao isso so pode ser fila do usuario). Sem nenhuma nossa na fila -> 0: o queue() mistura
        fila do usuario com playlist/autoplay e pular ali tiraria musicas que nao sao sobras."""
        uris = [x["uri"] for x in (self.sp.queue().get("queue") or []) if x and x.get("uri")]
        nossas = set(self._nossas)
        ini = next((i for i, u in enumerate(uris) if u in nossas), None)
        if ini is None or ini > 10:              # nada nosso (ou ambiguo demais): nao pula
            return 0
        k, vistas = ini, set()
        for u in uris[ini:]:
            if u not in nossas or u in vistas:   # acabou o bloco nosso (ou o queue() repetiu itens)
                break
            vistas.add(u)
            k += 1
        return min(k, 30)

    def _pular_e_voltar(self, k, s, tocar=None):
        """A API nao tem "limpar fila". Truque: com o Spotify mudo, cada "proxima" consome uma musica
        da fila; depois volta para a musica que estava tocando, no mesmo ponto, na mesma playlist e
        no mesmo estado (se estava pausado, termina pausado). tocar=lista -> em vez de voltar, toca ela."""
        self.limpando = True
        self.mudo = True
        try:
            time.sleep(0.35)                     # da tempo do controle() aplicar o mudo no mixer
            tocava = bool(s and s.get("is_playing"))
            if s:
                pos = int(s.get("progress_ms") or 0)
                if tocava:
                    pos += int((time.time() - s["_lido"]) * 1000)
            for _ in range(k):
                self.sp.next_track()
                time.sleep(0.25)
            time.sleep(0.3)
            if tocar or not s:
                if tocar:
                    self.sp.start_playback(uris=tocar)
                return
            self._voltar(s["item"]["uri"], pos, (s.get("context") or {}).get("uri"))
            if not tocava:
                time.sleep(0.4)
                self.sp.pause_playback()
            self._tocando = tocava
        finally:
            time.sleep(0.6)
            self.mudo = False
            self.limpando = False
            self._ultimo_status = 0.0

    def _voltar(self, uri, pos, contexto):
        """Volta para a musica no mesmo ponto, mantendo a playlist/album quando der."""
        if contexto and (":playlist:" in contexto or ":album:" in contexto):
            try:
                self.sp.start_playback(context_uri=contexto, offset={"uri": uri}, position_ms=pos)
                return
            except Exception:
                pass
        self.sp.start_playback(uris=[uri], position_ms=pos)

    def limpar_fila(self):
        """Botao "Limpar" / tecla L: tira da fila as recomendacoes do DJ que ainda nao tocaram.
        A musica atual continua no mesmo ponto e no mesmo estado (nao da play se estava pausado)."""
        def run():
            s = self._estado()
            k = self._sobras() if s else 0
            if not k:
                # o resto do "A seguir" e contexto (album/playlist) ou autoplay: a API nao deixa remover
                self.aviso = "Nada do DJ para limpar: o resto é da playlist ou do autoplay do Spotify, que a API não remove."
                return
            self._pular_e_voltar(k, s)
            self._guardar_nossas([])
            self.aviso = f"Fila limpa: tirei {k} música{'s' if k > 1 else ''}; a atual continua de onde estava."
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

    def musica_do_pedido(self, pedido):
        """Pedido que cita uma musica ("como stick season - noah kahan") -> info da faixa no Spotify
        (com as pistas de genero, como no joinha) ou None. So aceita se titulo E artista baterem."""
        import difflib
        import slm
        from recomendador import _norm

        def parece(a, b):
            a, b = _norm(a), _norm(b)
            return bool(a and b) and (b.startswith(a) or a in b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)

        for titulo, artista in slm.musica_citada(pedido):
            for q in (f"track:{titulo} artist:{artista}", f"{titulo} {artista}"):
                try:
                    itens = self.sp.search(q=q, type="track", limit=5)["tracks"]["items"]
                except Exception:
                    itens = []
                for it in itens:
                    if it and parece(titulo, it["name"]) and any(parece(artista, a["name"]) for a in it["artists"]):
                        info = {"id": it.get("id"), "uri": it["uri"], "titulo": it["name"],
                                "artista": ", ".join(a["name"] for a in it["artists"])}
                        return self.enriquecer(info, ler_atual=False)
        return None

    def enriquecer(self, info, ler_atual=True):
        """Pistas de genero para o DJ: nomes de playlists publicas onde a musica aparece.
        (A API em Development Mode nao informa mais o genero do artista nem o conteudo das playlists.)"""
        info = dict(info)
        try:                                  # le a musica atual na hora (o status da tela pode estar atrasado)
            s = self.sp.current_playback() if ler_atual else None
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
