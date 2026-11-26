"""Compara o DJ sem base (SLM recomendando de cabeca) com o DJ ancorado na base aberta.

Metrica: % de recomendacoes que existem de verdade no Spotify (titulo + artista encontrados).
Uso: python avaliar_slm.py   (precisa do Ollama e do Spotify configurado)
Saida: resultados/avaliacao_slm.txt
"""
import time
import unicodedata

import config
import slm
from players import SpotifyPlayer

PEDIDOS = ["musicas pra treinar", "algo triste pra madrugada", "rock classico pra dirigir",
           "funk brasileiro pra festa", "musica calma pra estudar", "rap americano anos 90",
           "pop animado", "indie alternativo", "eletronica pra danca", "mpb tranquila"]


def norm(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def existe(sp, artista, titulo):
    r = sp.search(q=f"track:{titulo} artist:{artista}", type="track", limit=5)["tracks"]["items"]
    return any(norm(titulo)[:12] in norm(it["name"]) and
               any(norm(artista)[:8] in norm(a["name"]) for a in it["artists"]) for it in r)


def main():
    sp = SpotifyPlayer().sp
    linhas, livre_ok, livre_tot, anc_ok, anc_tot = [], 0, 0, 0, 0
    t_livre, t_anc = 0.0, 0.0
    for p in PEDIDOS:
        t = time.time()
        livre = slm._chamar("Voce e um DJ. Monte uma fila de 6 musicas reais e conhecidas que atendam o pedido. "
                            + slm.FORMATO_SPOTIFY, p).get("musicas", [])
        t_livre += time.time() - t
        ok = [m for m in livre if isinstance(m, dict) and existe(sp, m.get("artista", ""), m.get("titulo", ""))]
        livre_ok += len(ok)
        livre_tot += len(livre)

        t = time.time()
        anc = slm.montar_fila(p)["musicas"]
        t_anc += time.time() - t
        ids = [m["uri"].split(":")[-1] for m in anc]
        achadas = []
        for i in ids:                      # consulta em lote e bloqueada no Development Mode
            try:
                if sp.track(i):
                    achadas.append(i)
            except Exception:
                pass
        anc_ok += len(achadas)
        anc_tot += len(anc)
        linhas.append(f"- {p}: sem base {len(ok)}/{len(livre)} | ancorado {len(achadas)}/{len(anc)}")
        print(linhas[-1])

    resumo = (f"SLM sem base (recomenda de cabeca): {livre_ok}/{livre_tot} existem "
              f"({100 * livre_ok / max(livre_tot, 1):.0f}%), {t_livre / len(PEDIDOS):.1f} s/pedido\n"
              f"SLM ancorado na base aberta:        {anc_ok}/{anc_tot} existem "
              f"({100 * anc_ok / max(anc_tot, 1):.0f}%), {t_anc / len(PEDIDOS):.1f} s/pedido\n")
    print("\n" + resumo)
    config.RESULTADOS.mkdir(exist_ok=True)
    (config.RESULTADOS / "avaliacao_slm.txt").write_text(resumo + "\n" + "\n".join(linhas), encoding="utf-8")


if __name__ == "__main__":
    main()
