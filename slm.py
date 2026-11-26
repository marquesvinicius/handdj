"""SLM local (Qwen3 via Ollama): o DJ do app.

Duas funcoes:
- pedido livre ("musicas pra treinar")  -> monta uma fila nova
- 👍 "mais como essa"                    -> recomenda musicas parecidas com a atual
  (a API do Spotify removeu o endpoint de recomendacoes: o SLM ocupa esse papel)

Com o Spotify, as recomendacoes sao ANCORADAS numa base aberta de ~114 mil faixas reais
(recomendador.py): o SLM interpreta o pedido em parametros e escolhe entre candidatas reais,
entao nao inventa musicas. No modo local ele escolhe do catalogo da pasta.
"""
import json
import re

import requests

import config

FORMATO_LOCAL = ('Responda apenas JSON: {"musicas": [<ids do catalogo>], '
                 '"comentario": "<1 frase curta em portugues, tom de DJ animado>"}')
FORMATO_SPOTIFY = ('Responda apenas JSON: {"musicas": [{"artista": "...", "titulo": "..."}], '
                   '"comentario": "<1 frase curta em portugues, tom de DJ animado>"}')


def _chamar(sistema, pedido):
    r = requests.post(config.OLLAMA_URL, timeout=90, json={
        "model": config.OLLAMA_MODELO,
        "messages": [{"role": "system", "content": sistema},
                     {"role": "user", "content": pedido}],
        "format": "json",   # forca saida em JSON valido
        "think": False,     # Qwen3: desliga o modo de raciocinio (resposta rapida)
        "stream": False,
        "options": {"temperature": 0.4},
    })
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def _catalogo_txt(catalogo):
    return "\n".join(f'{m["id"]}: {m["titulo"]} - {m["descricao"]}' for m in catalogo)


def _ids(resp):
    ids = []
    for i in resp.get("musicas", []):
        try:
            ids.append(int(i))
        except (TypeError, ValueError):
            pass
    resp["musicas"] = ids
    return resp


_rec = None


def _recomendador():
    global _rec
    if _rec is None:
        from recomendador import Recomendador
        _rec = Recomendador()
    return _rec


def interpretar(pedido):
    """Texto -> parametros que a base entende (o SLM so preenche campos, nao inventa musicas)."""
    rec = _recomendador()
    sistema = ("Voce traduz pedidos de musica em parametros. Escolha de 1 a 3 generos SOMENTE desta lista: "
               + ", ".join(rec.generos) + ". Estime tambem, de 0 a 1: energia, danca, valencia "
               "(0 = triste, 1 = alegre) e acustico. "
               'Responda apenas JSON: {"generos": [...], "energia": 0.0, "danca": 0.0, "valencia": 0.0, "acustico": 0.0}')
    return _chamar(sistema, pedido)


def _escolher(candidatas_txt, contexto, n=6):
    """O SLM escolhe entre candidatas reais (por indice) e escreve o comentario do DJ."""
    sistema = ("Voce e um DJ. Escolha " + str(n) + " musicas da lista abaixo que melhor atendem o contexto, "
               "variando artistas. Use SOMENTE os numeros da lista. "
               'Responda apenas JSON: {"escolhidas": [numeros], "comentario": "<1 frase curta em portugues, '
               'tom de DJ animado>"}\n\nLista:\n' + "\n".join(candidatas_txt))
    return _chamar(sistema, contexto)


def _fila_ancorada(idxs, contexto, n=6, evitar=()):
    rec = _recomendador()
    if evitar:
        ev = {u.split(":")[-1] for u in evitar}
        idxs = [i for i in idxs if rec.df.at[i, "track_id"] not in ev]
    if not idxs:
        return {"musicas": [], "comentario": ""}
    try:
        resp = _escolher(rec.descrever(idxs), contexto, n)
        escolha = []
        for k in resp.get("escolhidas", []):
            try:
                k = int(k)
            except (TypeError, ValueError):
                continue
            if 0 <= k < len(idxs) and idxs[k] not in escolha:
                escolha.append(idxs[k])
        comentario = resp.get("comentario", "")
    except Exception:
        escolha, comentario = [], ""
    if len(escolha) < 3:                       # SLM falhou: usa as melhores candidatas da base
        escolha = (escolha + [i for i in idxs if i not in escolha])[:n]
    comentario = re.sub(r"\s*\(\d+\)", "", comentario or "").strip()   # tira indices que o modelo deixa escapar
    return {"musicas": rec.faixas(escolha[:n]), "comentario": comentario or "Separei essas pra voce!"}


def montar_fila(pedido, catalogo=None):
    """Pedido livre. catalogo=None -> Spotify, ancorado na base aberta."""
    if catalogo is None:
        params = interpretar(pedido)
        idxs, _ = _recomendador().por_parametros(params)
        return _fila_ancorada(idxs, f"Pedido do usuario: {pedido}")
    return _ids(_chamar("Voce e um DJ. Escolha de 2 a 5 musicas SOMENTE do catalogo abaixo "
                        "para atender o pedido. " + FORMATO_LOCAL + "\n\nCatalogo:\n"
                        + _catalogo_txt(catalogo), pedido))


def parecidas(info, catalogo=None):
    """👍: musicas parecidas com a que esta tocando."""
    atual = f'{info.get("artista", "")} - {info.get("titulo", "")}'
    if catalogo is None:
        rec = _recomendador()
        sem = rec.semente(info.get("id"), info.get("artista"), info.get("titulo"))
        contexto = f"Musica tocando agora: {atual}. Quero mais musicas nessa vibe."
        if sem:                                  # musica (ou artista) esta na base: vizinhos reais
            return _fila_ancorada(rec.parecidas(sem, n=24), contexto, evitar=info.get("evitar", ()))
        # nao esta na base: usa os nomes das playlists publicas onde ela aparece como pista de genero
        playlists = info.get("playlists") or []
        dicas = rec.generos_por_texto(playlists + [atual])
        params = interpretar(f"Musica: {atual}. Playlists onde ela aparece: {'; '.join(playlists[:8])}. "
                             f"Generos provaveis: {', '.join(dicas) or 'desconhecido'}.")
        if dicas:                                # as pistas das playlists mandam nos generos
            params["generos"] = dicas
        idxs, _ = rec.por_parametros(params, n=24, estrito=bool(dicas))
        return _fila_ancorada(idxs, contexto + (f" Estilo: {', '.join(dicas)}." if dicas else ""),
                              evitar=info.get("evitar", ()))
    outras = [m for m in catalogo if m["id"] != info.get("id")]
    return _ids(_chamar("Voce e um DJ. Escolha de 2 a 4 musicas do catalogo mais parecidas "
                        "em clima com a musica atual. " + FORMATO_LOCAL + "\n\nCatalogo:\n"
                        + _catalogo_txt(outras),
                        f"Musica atual: {atual} ({info.get('descricao', '')})"))


if __name__ == "__main__":  # teste rapido sem webcam: python slm.py
    cat = json.loads(config.CATALOGO.read_text(encoding="utf-8"))
    print(montar_fila("quero algo triste pra ouvir de madrugada", cat))
    print(parecidas({"artista": "Kanye West", "titulo": "Stronger", "id": 2,
                     "descricao": cat[1]["descricao"]}, cat))
    print(parecidas({"artista": "Kanye West", "titulo": "Runaway"}))
    print(montar_fila("algo animado pra treinar"))
