Leia o HANDOFF.md desta pasta inteiro antes de qualquer coisa. Ele tem o contexto do projeto, as restrições da API do Spotify que já descobrimos e as regras de trabalho.

Contexto rápido: é o HandDJ, meu trabalho final (Redes Neurais + SLM). A apresentação é em 30/11, então quero mudanças pequenas e seguras, sem refatorar a arquitetura e sem features que eu não pedi.

Antes de mexer:
1. Faça `git init` com um .gitignore que proteja `.cache`, `config.py`, `config.backup.py`, `.venv/` e `dados/`, e um commit inicial do estado atual. Commits sem atribuição do Claude.
2. Leia `players.py` (SpotifyPlayer), `slm.py`, `recomendador.py` e `app_simples.py`.

Depois resolva, nesta ordem, os itens da seção 5 do HANDOFF:
- 5.1 bug da fila do Spotify: joinha enche a fila com ~20, depois sobram 6, a música pausa e volta; Limpar dá play sem eu pedir. Prefira `add_to_queue` quando a fila do usuário estiver limpa; não reinicie a música; preserve a pausa.
- 5.2 atalho L = limpar fila.
- 5.3 selo "Spotify conectado" com o ícone no painel.
- 5.4 campo de pedido ao DJ crescendo com o texto.
- 5.5 pedido de música específica ("músicas como stick season - noah kahan" → toca ela primeiro e depois similares).

Para cada item: explique em 2–3 linhas a causa ou o plano, implemente, teste o que der sem câmera (scripts temporários + PNG renderizado com frame sintético, nunca frames reais da webcam) e faça um commit separado. Antes de qualquer teste que mexa na minha fila real do Spotify, me avise e espere eu deixar o Spotify tocando.

No fim, me diga em poucas linhas o que eu preciso testar com a mão e no Spotify, e atualize o README.md pra versão atual (um modo só, sem abas).
