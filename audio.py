"""Motor de audio proprio: toca a musica em blocos e aplica efeitos em tempo real.

Energia (velocidade do movimento), tensao (pinca) e drop mudam o som enquanto
a musica toca: e o que faz a musica "seguir" a mao. Tambem expoe o nivel e o espectro para a visualizacao.
"""
import subprocess
import threading
import time

import miniaudio
import numpy as np
import sounddevice as sd
from scipy.signal import butter, lfilter

SR = 44100
BLOCO = 1024
SCR_TAU = 0.06     # scratch: o disco alcanca a mao em ~60 ms (mola amortecida, sem "teletransporte")
SCR_VMAX = 4.0     # velocidade maxima do disco no scratch (4x)
JANELA_FFT = 2048


def decodificar(caminho):
    """Arquivo de audio -> array float32 (n, 2). Aceita MP3 e, via ffmpeg, M4A etc."""
    try:
        d = miniaudio.decode_file(str(caminho), output_format=miniaudio.SampleFormat.FLOAT32,
                                  nchannels=2, sample_rate=SR)
        return np.frombuffer(d.samples, dtype=np.float32).reshape(-1, 2)
    except miniaudio.DecodeError:
        import imageio_ffmpeg  # ffmpeg embutido, sem instalar nada no sistema
        out = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(caminho),
             "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
            capture_output=True, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return np.frombuffer(out, dtype=np.float32).reshape(-1, 2)


class MotorAudio:
    def __init__(self):
        self._lock = threading.Lock()
        self.audio = None
        self.posf = 0.0
        self.tocando = False
        self.fim = False
        self.volume = 0.8       # volume geral (teclas + e -)
        self.energia = 0.0      # 0..1 velocidade/brutalidade do movimento: + grave, + brilho, + distorcao
        self.tensao = 0.0       # 0..1 build-up da pinca: tira o grave, chiado subindo, volume cai
        self.explosao = 0.0     # 0..1 drop/golpe: soco de grave e volume
        self.afundar = 0.0      # 0..1 pinca pra baixo: desacelera (tom cai) e abafa
        self.filtro_dj = 0.0    # -1..1 pinca pro lado: <0 abafa (passa-baixa), >0 afina (passa-alta)
        self.stutter = False    # pinca chacoalhando: repete o pedacinho atual
        self._af = 0.0
        self._fdj = 0.0
        self._loop_ini, self._loop_off = None, 0
        self.efeitos = True     # False = som limpo (so volume), usado pelo app_simples
        # --- efeitos de disco (aba DJ) ---
        self.pitch = 1.0        # velocidade/tom: 0.7 (lento, grave) .. 1.3 (rapido, agudo)
        self._pitch = 1.0
        self._disco = 1.0       # 0 = disco parado, 1 = girando normal (tape stop / start)
        self._modo_disco = None  # "parar" | "partir" | None
        self._rewind_ate = 0.0  # ate quando o disco esta voltando
        self.giro = 0.0         # mao girando o "prato": soma na velocidade (<0 = disco voltando)
        self.prato = None       # se nao for None: a mao segura o disco e esta e a velocidade (scratch)
        self.scratch = None     # scratch de verdade: deslocamento do disco em segundos (None = soltou)
        self._scr_ancora = None
        self._scr_v = 0.0           # velocidade atual do disco no scratch
        self._soltando = False      # soltou o scratch: o disco acelera suave ate a velocidade normal
        self._zi_scrlp = np.zeros((1, 2))
        self._giro = 0.0
        self._en = 0.0
        self._te = 0.0
        self._vol_atual = 0.0
        self._zi = np.zeros((2, 2))
        self._zi_grave = np.zeros((2, 2))
        self._zi_hp = np.zeros((2, 2))
        self._b_grave, self._a_grave = butter(2, 150 / (SR / 2))
        # chiado de vinil (scratch): ruido filtrado em banda media
        self._b_scr, self._a_scr = butter(2, [700 / (SR / 2), 3200 / (SR / 2)], btype="band")
        self._zi_scr = np.zeros((4, 2))
        self._te_s = 0.0
        self._ultimos = np.zeros((JANELA_FFT, 2), dtype=np.float32)
        self.nivel = 0.0
        self.stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32",
                                      blocksize=BLOCO, callback=self._callback)
        self.stream.start()

    def tape_stop(self):
        """Disco freia ate parar (~0,8 s) e entao pausa."""
        self._modo_disco = "parar"

    def tape_start(self):
        """Disco volta a girar acelerando (~0,6 s)."""
        self._disco = min(self._disco, 0.05)
        self._modo_disco = "partir"
        self.tocando = True

    def voltar(self, segundos=0.8):
        """Rewind: o disco gira ao contrario por um instante."""
        self._rewind_ate = time.time() + segundos

    def carregar(self, audio):
        with self._lock:
            self.audio, self.posf, self.fim = audio, 0.0, False
            self._zi[:] = 0

    def _callback(self, out, frames, _t, _status):
        with self._lock:
            if self.audio is None or not self.tocando:
                out[:] = 0
                self.nivel *= 0.85
                return
            n = len(self.audio)
            self._af += (self.afundar - self._af) * (0.15 if self.afundar > self._af else 0.5)
            if self.stutter:
                # loop de 1/8 de segundo a partir de onde estava
                if self._loop_ini is None:
                    self._loop_ini, self._loop_off = int(self.posf), 0
                L = int(SR * 0.125)
                idx = self._loop_ini + (self._loop_off + np.arange(frames)) % L
                self._loop_off = (self._loop_off + frames) % L
                bloco = self.audio[np.clip(idx, 0, n - 1)]
            else:
                self._loop_ini = None
                dt = frames / SR
                if self._modo_disco == "parar":
                    self._disco = max(0.0, self._disco - dt / 0.8)
                    if self._disco == 0.0:
                        self.tocando, self._modo_disco = False, None
                elif self._modo_disco == "partir":
                    self._disco = min(1.0, self._disco + dt / 0.6)
                    if self._disco == 1.0:
                        self._modo_disco = None
                self._pitch += (self.pitch - self._pitch) * 0.2
                rel = vel = None            # rel: deslocamento de cada amostra no bloco (scratch usa rampa)
                if self.scratch is None and self._scr_ancora is not None:
                    self._soltando = True               # soltou o disco
                if self.scratch is not None or self._soltando:
                    # a mao e o disco: a POSICAO da musica segue a posicao da mao (como no toca-discos).
                    # Mao parada = som parado; ida e volta = o "wiki-wiki" do scratch.
                    if self.scratch is not None and (self._scr_ancora is None or self._soltando):
                        if self._scr_ancora is None:
                            self._scr_v = 0.0
                            self._zi_scrlp[:] = 0
                        self._scr_ancora, self._soltando = self.posf - self.scratch * SR, False
                    v0 = self._scr_v
                    if self.scratch is not None:
                        alvo = self._scr_ancora + self.scratch * SR
                        # mola: a velocidade persegue a mao suavemente (a camera so manda ~15 posicoes por s)
                        desejada = float(np.clip((alvo - self.posf) / (SCR_TAU * SR), -SCR_VMAX, SCR_VMAX))
                        self._scr_v = v0 + (desejada - v0) * 0.5
                    else:
                        # soltou: da velocidade em que a mao largou ate a normal em ~0,4 s (como soltar o vinil)
                        normal = (1.0 - 0.3 * self._af) * self._pitch
                        self._scr_v = v0 + (normal - v0) * 0.18
                        if abs(self._scr_v - normal) < 0.02:
                            self._scr_v = normal
                            self._soltando, self._scr_ancora = False, None
                            self._disco, self._modo_disco, self._giro = 1.0, None, 0.0
                    vel = np.linspace(v0, self._scr_v, frames, endpoint=False)   # rampa: sem degraus/estalos
                    rel = np.concatenate(([0.0], np.cumsum(vel[:-1])))
                    taxa = float(vel.sum() / frames)
                    self._giro = 0.0
                elif self.prato is not None:            # disco na velocidade da mao
                    self._giro += (self.prato - self._giro) * 0.6
                    taxa = self._giro
                else:
                    self._giro += (self.giro - self._giro) * 0.35
                    taxa = (1.0 - 0.3 * self._af) * self._pitch * self._disco + self._giro
                if time.time() < self._rewind_ate:
                    taxa, rel, vel = -2.5, None, None   # disco voltando
                if rel is None:
                    rel = taxa * np.arange(frames)
                if rel.min() < 0:
                    self.posf = max(self.posf, -rel.min() + 2)
                idx = self.posf + rel
                i0 = idx.astype(np.int64)
                if i0[-1] + 1 >= n:
                    self.fim = True
                    i0 = np.clip(i0, 0, n - 2)
                    idx = np.clip(idx, 0, n - 2)
                fr = (idx - i0)[:, None].astype(np.float32)
                bloco = self.audio[i0] * (1 - fr) + self.audio[i0 + 1] * fr
                self.posf += taxa * frames
                if vel is not None:
                    # como no vinil: disco quase parado = quase silencio, e lento = abafado
                    va = np.abs(vel)
                    ganho = np.clip(va / 0.7, 0, 1) ** 1.5
                    fc = 300 + 17700 * min(float(va.mean()), 1.0) ** 2   # na velocidade normal fica transparente
                    b, a_ = butter(1, fc / (SR / 2))
                    bloco, self._zi_scrlp = lfilter(b, a_, bloco, axis=0, zi=self._zi_scrlp)
                    bloco = (bloco * ganho[:, None]).astype(np.float32)

        if not self.efeitos:  # modo simples: som original + efeitos de DJ pontuais
            cru = bloco
            te = self._te_s = self._te_s + (self.tensao - self._te_s) * 0.25
            ex = self.explosao
            if te > 0.02:     # pinca subindo: passa-alta (o grave some) + chiado crescente
                b, a_ = butter(2, (30 * (70 ** te)) / (SR / 2), btype="high")
                bloco, self._zi_hp = lfilter(b, a_, bloco, axis=0, zi=self._zi_hp)
                bloco = bloco + np.random.randn(frames, 2) * (0.05 * te ** 1.5)
            else:
                self._zi_hp[:] = 0
            if ex > 0.02:     # soltou a pinca: DROP com grave reforcado
                grave, self._zi_grave = lfilter(self._b_grave, self._a_grave, cru, axis=0, zi=self._zi_grave)
                bloco = bloco + grave * (2.2 * ex)
            bloco = bloco.astype(np.float32)
            self._ultimos = np.vstack([self._ultimos[frames:], bloco])
            self.nivel = float(np.sqrt(np.mean(bloco ** 2)))
            v0 = self._vol_atual
            alvo = self.volume * (1 - 0.3 * te) * (1 + 0.3 * ex)
            self._vol_atual += (alvo - v0) * 0.3
            out[:] = np.tanh(bloco * np.linspace(v0, self._vol_atual, frames)[:, None] * 1.1) / 1.05
            return

        cru = bloco
        # suaviza as mudancas para nao estalar
        self._en += (self.energia - self._en) * 0.3
        self._te += (self.tensao - self._te) * 0.25
        en, te, ex = self._en, self._te, self.explosao

        self._fdj += (self.filtro_dj - self._fdj) * 0.12   # volta suave ao soltar
        fdj = self._fdj

        # 1) passa-baixa: quente em repouso, abre com a energia; fecha com filtro<0 e com afundar
        f = min(1.0, 0.82 + 0.18 * en + ex)
        if fdj < 0:
            f = min(f, 1.0 + fdj * 0.75)
        f = min(f, 1.0 - 0.45 * self._af)
        if f < 0.97:
            b, a = butter(2, min(200 * (100 ** f) / (SR / 2), 0.99))
            bloco, self._zi = lfilter(b, a, bloco, axis=0, zi=self._zi)
        else:
            self._zi[:] = 0

        # 2) passa-alta: tensao (grave some) e filtro>0; chiado crescente so na tensao
        hp = max(te, fdj * 0.9)
        if hp > 0.02:
            b, a = butter(2, (30 * (70 ** hp)) / (SR / 2), btype="high")
            bloco, self._zi_hp = lfilter(b, a, bloco, axis=0, zi=self._zi_hp)
        else:
            self._zi_hp[:] = 0
        if te > 0.02:
            bloco = bloco + np.random.randn(frames, 2) * (0.06 * te ** 1.5)

        # 3) grave extra: energia e drop (some durante a tensao)
        grave, self._zi_grave = lfilter(self._b_grave, self._a_grave, cru, axis=0, zi=self._zi_grave)
        bloco = bloco + grave * ((0.9 * en + 2.2 * ex) * (1 - te))
        bloco = bloco.astype(np.float32)

        # visualizacao usa o som antes do volume
        self._ultimos = np.vstack([self._ultimos[frames:], bloco])
        self.nivel = float(np.sqrt(np.mean(bloco ** 2)))

        # 4) volume + distorcao (drive) proporcional a energia
        v0 = self._vol_atual
        alvo = self.volume * (1 - 0.35 * te) * (1 + 0.35 * ex)
        self._vol_atual += (alvo - v0) * 0.3
        ganho = np.linspace(v0, self._vol_atual, frames)[:, None]
        drive = 1.0 + 2.5 * en + 1.5 * ex
        out[:] = np.tanh(bloco * ganho * drive) / drive ** 0.4

    def espectro(self, bandas=32):
        """Energia por faixa de frequencia (0..1) para desenhar as barras."""
        x = self._ultimos.mean(axis=1) * np.hanning(JANELA_FFT)
        mag = np.abs(np.fft.rfft(x))
        bordas = np.unique(np.geomspace(2, len(mag) - 1, bandas + 1).astype(int))
        e = np.array([mag[a:b].mean() if b > a else 0 for a, b in zip(bordas[:-1], bordas[1:])])
        return np.clip(np.log1p(e) / 4.0, 0, 1)
