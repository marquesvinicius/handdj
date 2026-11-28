# Copie este arquivo para config.py e preencha as chaves do Spotify.
"""Configuracoes do DJ de Mao. Mude aqui, nao no codigo."""
from pathlib import Path

BASE = Path(__file__).resolve().parent

# "local" (pasta de MP3, offline) ou "spotify" (precisa de internet + Premium)
MODO = "local"

# --- Modo local ---
PASTA_MUSICAS = BASE.parent / "mp3-musics"
CATALOGO = BASE / "musicas.json"

# --- Modo Spotify ---
# Crie um app em https://developer.spotify.com/dashboard e preencha.
# Redirect URI no painel do Spotify deve ser exatamente igual ao abaixo.
SPOTIFY_CLIENT_ID = "seu_client_id"
SPOTIFY_CLIENT_SECRET = "seu_client_secret"
SPOTIFY_REDIRECT_URI = "http://127.0.0.1:8888/callback"

# --- SLM (Ollama) ---
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODELO = "qwen3:1.7b"

# --- Rede neural de gestos ---
DADOS_GESTOS = BASE / "dados" / "gestos.csv"
MODELO_GESTOS = BASE / "modelos" / "gestos.joblib"
RESULTADOS = BASE / "resultados"  # graficos para o banner

# Classe -> acao. A ordem define as teclas na coleta (1, 2, 3, 4, 5).
GESTOS = {
    "punho": "play / pause",          # punho
    "paz": "proxima",                 # paz e amor
    "indicador": "anterior",          # indicador
    "aberta": "reger (maestro)",      # mao aberta: subir = crescendo, descer = diminuendo, rapido = explosao
    "joinha": "DJ: mais como essa",   # joinha: o SLM monta uma fila parecida com a atual
}

# --- Pinca (sinal de OK) = tensao; soltar = DROP ---
PINCA_FECHA = 0.35     # abertura polegar-indicador (relativa ao tamanho da mao) para "pegar"
PINCA_ABRE = 0.55      # abertura para "soltar" (maior que FECHA: evita piscar)
SENS_TENSAO = 2.2      # tambem vale para afundar e filtro
PINCA_TRAVA = 0.05     # quanto mover (fracao da tela) para travar a direcao do efeito
SENS_VOLUME = 1.6      # quanto o volume muda por altura de tela arrastando o indicador      # quanto a tensao sobe por "altura de tela" que a mao sobe segurando

# --- Energia do movimento ---
VEL_MIN = 0.4          # abaixo dessa velocidade (telas/s) a mao conta como parada
VEL_MAX = 3.0          # velocidade (acima do minimo) que leva a energia a 100%
TRANCO = 2.5           # salto de velocidade num frame que conta como golpe

CONFIANCA_MIN = 0.70   # probabilidade minima para aceitar um gesto
FRAMES_ESTAVEIS = 6    # gesto precisa se repetir N frames seguidos
COOLDOWN_S = 1.2       # tempo minimo entre duas acoes
CAMERA = 0             # indice da webcam
