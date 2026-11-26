"""Recomendador ancorado em dados reais (RAG para o SLM).

Problema: um SLM pequeno (Qwen3 1.7B) inventa nomes de musicas quando recomenda "de cabeca".
Solucao: o SLM nunca cria musicas. Ele so
  1) traduz o pedido em parametros (generos da base + energia, danca, valencia, acustico) e
  2) escolhe, entre candidatas REAIS recuperadas da base, quais tocar e escreve o comentario.

Base: spotify-tracks-dataset (maharshipandya, Hugging Face) - ~114 mil faixas, 114 generos,
atributos de audio e o ID do Spotify de cada faixa (vai direto para a fila, sem busca).

Modelo de recuperacao: atributos padronizados + vizinhos mais proximos (k-NN, sklearn),
"treinado" (ajustado) uma vez e salvo em modelos/recomendador.joblib.
"""
import difflib
import json
import random
import unicodedata

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config

BASE = config.BASE / "dados" / "spotify_tracks.parquet"
MODELO = config.BASE / "modelos" / "recomendador.joblib"
ATRIBUTOS = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
             "speechiness", "loudness", "tempo"]
# parametros que o SLM consegue estimar a partir de texto (0..1)
# generos de nicho/regionais: so entram se o pedido ou a musica atual forem desse genero
REGIONAIS = {"indian", "pop-film", "cantopop", "mandopop", "j-pop", "j-rock", "j-idol", "j-dance", "k-pop",
             "anime", "iranian", "turkish", "malay", "swedish", "german", "french", "spanish", "brazil", "mpb",
             "sertanejo", "pagode", "forro", "samba", "tango", "salsa", "latin", "latino", "world-music",
             "children", "kids", "disney", "comedy", "sleep", "opera", "show-tunes", "gospel"}
# palavras que aparecem em nomes de playlists/titulos -> generos da base
PALAVRAS_GENERO = {
    "piseiro": ["forro", "sertanejo"], "pisadinha": ["forro"], "forro": ["forro"], "vaquejada": ["forro"],
    "arrocha": ["sertanejo", "forro"], "sertanejo": ["sertanejo"], "modao": ["sertanejo"], "buteco": ["sertanejo"],
    "boteco": ["sertanejo"], "agro": ["sertanejo"], "funk": ["funk", "brazil"], "baile": ["funk", "brazil"],
    "pagode": ["pagode", "samba"], "pagodinho": ["pagode"], "samba": ["samba", "pagode"], "mpb": ["mpb"],
    "bossa": ["mpb"], "gospel": ["gospel"], "louvor": ["gospel"], "worship": ["gospel"], "trap": ["hip-hop"],
    "rap": ["hip-hop"], "hiphop": ["hip-hop"], "rock": ["rock"], "metal": ["metal"], "punk": ["punk"],
    "indie": ["indie"], "eletronica": ["electronic", "edm"], "edm": ["edm"], "house": ["house"],
    "techno": ["techno"], "reggaeton": ["reggaeton"], "kpop": ["k-pop"], "lofi": ["chill", "study"],
    "jazz": ["jazz"], "blues": ["blues"], "emo": ["emo"], "rnb": ["r-n-b"], "soul": ["soul"],
    "reggae": ["reggae"], "country": ["country"], "classica": ["classical"], "classical": ["classical"],
}
PARAM_SLM = {"danca": "danceability", "energia": "energy", "valencia": "valence", "acustico": "acousticness"}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum() or ch == " ").strip()


def treinar():
    """Le a base, limpa e ajusta o k-NN. Roda uma vez (python recomendador.py)."""
    d = pd.read_parquet(BASE)
    d = d.dropna(subset=["track_id", "artists", "track_name"])
    # a mesma faixa aparece em varios generos: junta os generos e mantem uma linha por faixa
    generos = d.groupby("track_id")["track_genre"].apply(lambda g: sorted(set(g)))
    d = d.sort_values("popularity", ascending=False).drop_duplicates("track_id").set_index("track_id")
    d["generos"] = generos
    d = d[d["popularity"] >= 15].reset_index()          # tira faixas obscuras/duplicatas ruins
    d["artista_principal"] = d["artists"].str.split(";").str[0]
    d["artista_norm"] = d["artista_principal"].map(_norm)
    d["todos_norm"] = d["artists"].map(lambda s: ";" + ";".join(_norm(a) for a in str(s).split(";")) + ";")

    escala = StandardScaler().fit(d[ATRIBUTOS])
    X = escala.transform(d[ATRIBUTOS])
    knn = NearestNeighbors(n_neighbors=60, metric="euclidean").fit(X)
    colunas = ["track_id", "artists", "artista_principal", "artista_norm", "todos_norm", "track_name",
               "popularity", "generos"] + ATRIBUTOS
    MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"df": d[colunas], "escala": escala, "knn": knn,
                 "lista_generos": sorted({g for gs in d["generos"] for g in gs})}, MODELO)
    return len(d)


class Recomendador:
    def __init__(self):
        if not MODELO.exists():
            treinar()
        m = joblib.load(MODELO)
        self.df, self.escala, self.knn = m["df"], m["escala"], m["knn"]
        self.generos = m["lista_generos"]
        self.X = self.escala.transform(self.df[ATRIBUTOS])

    # ---------- utilidades ----------
    def validar_generos(self, nomes):
        """Mapeia o que o SLM escreveu para generos que existem na base (tolera erro de digitacao)."""
        ok = []
        for n in nomes or []:
            n = _norm(n).replace(" ", "-")
            achado = n if n in self.generos else (difflib.get_close_matches(n, self.generos, 1, 0.75) or [None])[0]
            if achado and achado not in ok:
                ok.append(achado)
        return ok

    def generos_por_texto(self, textos, maximo=3):
        """Conta palavras-chave de genero em textos (ex.: nomes de playlists onde a musica aparece)."""
        cont = {}
        for t in textos or []:
            n = " " + _norm(t).replace("-", "").replace("&", " ") + " "
            n = n.replace("hip hop", "hiphop").replace("k pop", "kpop").replace("lo fi", "lofi")
            for palavra, gens in PALAVRAS_GENERO.items():
                if palavra in n:
                    for k, g in enumerate(gens):
                        cont[g] = cont.get(g, 0) + (2 if k == 0 else 1)
        return [g for g, _ in sorted(cont.items(), key=lambda x: -x[1])][:maximo]

    def semente(self, track_id=None, artista=None, titulo=None):
        """Acha a musica atual na base: por ID do Spotify, por titulo+artista ou so pelo artista."""
        df = self.df
        if track_id:
            r = df.index[df["track_id"] == track_id]
            if len(r):
                return {"tipo": "faixa", "idx": int(r[0])}
        a = _norm((artista or "").split(",")[0])
        if a:
            do_artista = df[df["artista_norm"] == a]
            if titulo is not None and len(do_artista):
                t = _norm(titulo)
                mesma = do_artista[do_artista["track_name"].map(_norm) == t]
                if len(mesma):
                    return {"tipo": "faixa", "idx": int(mesma.index[0])}
            if len(do_artista):
                return {"tipo": "artista", "idxs": do_artista.index.tolist()}
            # artista so aparece em participacoes (feat.)
            com_ele = df[df["todos_norm"].str.contains(";" + a + ";", regex=False)]
            if len(com_ele):
                return {"tipo": "artista", "idxs": com_ele.index.tolist(), "artista": a}
        return None

    def _permitidas(self, idxs, gens):
        """Tira faixas de generos regionais/de nicho que nao foram pedidos."""
        bloqueados = REGIONAIS - set(gens)
        return [i for i in idxs if not (bloqueados & set(self.df.at[i, "generos"]))]

    def _diversificar(self, idxs, n, excluir_artistas=(), por_artista=1):
        escolhidas, cont = [], {}
        for i in idxs:
            a = self.df.at[i, "artista_norm"]
            if a in excluir_artistas or cont.get(a, 0) >= por_artista:
                continue
            cont[a] = cont.get(a, 0) + 1
            escolhidas.append(int(i))
            if len(escolhidas) >= n:
                break
        return escolhidas

    # ---------- recuperacao ----------
    def parecidas(self, sem, n=12):
        """Candidatas parecidas com a semente (vizinhos no espaco de atributos, priorizando os generos dela)."""
        if sem["tipo"] == "faixa":
            alvo = self.X[sem["idx"]][None, :]
            gens = set(self.df.at[sem["idx"], "generos"])
            artista = {self.df.at[sem["idx"], "artista_norm"]}
        else:
            alvo = self.X[sem["idxs"]].mean(axis=0, keepdims=True)
            gens = {g for i in sem["idxs"] for g in self.df.at[i, "generos"]}
            artista = {sem.get("artista") or self.df.at[sem["idxs"][0], "artista_norm"]}
        # vizinhos no espaco de atributos, mas so entre faixas que compartilham genero com a semente
        # e com alguma popularidade (evita sugestoes aleatorias de outros nichos)
        pool = self.df.index[self.df["generos"].map(lambda g: bool(gens & set(g)))
                             & (self.df["popularity"] >= 35)]
        if len(pool) < 30:
            pool = self.df.index[self.df["popularity"] >= 35]
        dist = np.linalg.norm(self.X[pool] - alvo, axis=1)
        ordem = self._permitidas(pool[np.argsort(dist)].tolist(), gens)
        return self._diversificar(ordem, n, excluir_artistas=artista)

    def por_parametros(self, params, n=12, estrito=False):
        """Candidatas para um pedido em texto: filtra pelos generos e aproxima energia/danca/valencia."""
        gens = set(self.validar_generos(params.get("generos", [])))
        df = self.df
        df = df[df["popularity"] >= 35]
        base = df[df["generos"].map(lambda g: bool(gens & set(g)))] if gens else df
        if len(base) < 20 and not estrito:
            base = df
        cols, alvo = [], []
        for chave, col in PARAM_SLM.items():
            v = params.get(chave)
            if isinstance(v, (int, float)):
                cols.append(col)
                alvo.append(float(np.clip(v, 0, 1)))
        if cols:
            dist = np.abs(base[cols].to_numpy() - np.array(alvo)).mean(axis=1)
        else:
            dist = np.zeros(len(base))
        nota = dist - 0.002 * base["popularity"].to_numpy()       # leve preferencia por faixas conhecidas
        ordem = base.index[np.argsort(nota)][:300].tolist()
        topo = ordem[:40]
        random.shuffle(topo)                                         # um pouco de variedade entre pedidos
        ordem = self._permitidas(topo + ordem[40:], gens)
        return self._diversificar(ordem, n), sorted(gens)

    def descrever(self, idxs):
        return [f'{k}: {self.df.at[i, "artists"].replace(";", ", ")} - {self.df.at[i, "track_name"]} '
                f'({", ".join(self.df.at[i, "generos"][:2])})' for k, i in enumerate(idxs)]

    def faixas(self, idxs):
        return [{"uri": "spotify:track:" + self.df.at[i, "track_id"],
                 "nome": f'{self.df.at[i, "artista_principal"]} - {self.df.at[i, "track_name"]}'} for i in idxs]


if __name__ == "__main__":
    print("faixas na base:", treinar())
    r = Recomendador()
    s = r.semente(artista="Kanye West", titulo="Runaway")
    print("semente Kanye:", s and s["tipo"], len(s.get("idxs", [])) if s else 0)
    if s:
        print("\n".join(r.descrever(r.parecidas(s)[:6])))
    idx, gens = r.por_parametros({"generos": ["hip hop", "rnb"], "energia": 0.3, "valencia": 0.2})
    print("\npedido triste hip-hop ->", gens)
    print("\n".join(r.descrever(idx[:6])))
    print(json.dumps(r.faixas(idx[:2]), ensure_ascii=False))
