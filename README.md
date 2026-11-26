# HandDJ

Controle de música por gestos (Redes Neurais) + DJ em linguagem natural (SLM local: Qwen3 via Ollama).
(No banner/formulário do evento o projeto aparece como "DJ de Mão".)

## Versão para o evento: `python app_simples.py`

Fonte de música: começa no **áudio local**; tecla **S** conecta/desconecta o **Spotify**.

| Aba PLAYER | Local | Spotify |
|---|---|---|
| ✊ punho | play / pause | play / pause (tecla de mídia) |
| ✋ passar a mão rápido | → próxima · ← anterior | idem (tecla de mídia) |
| ☝️ indicador arrastando | volume | volume do Spotify no mixer do Windows (sem API) |
| 👍 joinha | curtir | **DJ (SLM) põe músicas parecidas na fila** |
| ✌️ paz | aba DJ | bloqueado (efeitos precisam do áudio local) |

Aba DJ (só local): ✋ desenhar círculos = prato (horário acelera, anti-horário volta) · ☝️ arrastar = pitch ·
✊ tape stop/start · ✌️ volta.

**Mini player:** botão "Mini player" no painel (clique) ou tecla **M** → janelinha no canto da tela, sempre por cima,
com a câmera (luzes e gestos), a música e o volume. O ícone no canto do mini (ou M) volta ao normal.

Teclado: Enter = pedido livre ao DJ · ← → faixas · + − volume · S Spotify · M mini · L luzes · D diagnóstico
(mostra as medidas de swipe/círculo para calibrar) · F tela cheia · V painel · Q sair.

Ajustes no topo de `app_simples.py`: SEGURAR_S, LIBERAR_S (gatilho), SWIPE_DIST/SWIPE_VEL, GIRO_RAIO_MIN/GIRO_ZONA/GIRO_SENS.

## DJ ancorado em dados (SLM + base aberta)

O Qwen3 1.7B, sozinho, inventa músicas. Por isso ele **não cria músicas**: só traduz o pedido em
parâmetros e escolhe entre candidatas **reais** recuperadas de uma base aberta (RAG).

- Base: `dados/spotify_tracks.parquet` (spotify-tracks-dataset, maharshipandya, Hugging Face): ~114 mil faixas,
  114 gêneros, atributos de áudio e o ID do Spotify. Após limpeza: 72.394 faixas.
- `recomendador.py`: padroniza os atributos e ajusta um k-NN (sklearn), salvo em `modelos/recomendador.joblib`
  (`python recomendador.py` refaz).
- Pedido livre: SLM → JSON com gêneros da base + energia/dança/valência/acústico → busca na base → SLM escolhe 6
  e escreve o comentário.
- 👍 "mais como essa": acha a música atual na base (ID, título+artista ou artista, inclusive em participações) →
  vizinhas no espaço de atributos que compartilham gênero → SLM escolhe. Se não achar, o SLM descreve o estilo e a
  base busca.
- As faixas vão direto pra fila pelo ID (sem busca por texto).
- `python avaliar_slm.py` compara os dois jeitos. Resultado (25/11, 10 pedidos): **sem base 38% das sugestões
  existiam (21/55); ancorado 100% (60/60)**; ~3 s vs ~5 s por pedido. A checagem "sem base" é aproximada
  (busca título+artista no Spotify).

## Bordas da tela

A detecção piora quando parte da mão sai da imagem. Agora: modelo do MediaPipe mais preciso (complexidade 1,
mesmo FPS, porque o limite é a câmera: ~15 fps em 640×480 com pouca luz), arrasto mais sensível (não precisa ir
até a borda) e, se a mão encostar na borda, o gesto é ignorado e aparece "traga a mão mais para o centro".
Mais luz no ambiente aumenta o FPS da câmera.

`app.py` é a versão experimental com efeitos de "flow" (energia, tensão/drop, etc.).


## Arquitetura

```
Webcam → MediaPipe Hands (CNN pré-treinada) → 21 pontos (x,y,z) → normalização (63 features)
       → MLP treinada por mim (63→64→32→4, ReLU, softmax) → gesto → Player

Pedido em texto → Qwen3 1.7B (Ollama, local, saída JSON) → fila de músicas → Player

Player = LocalPlayer (MP3, offline)  ou  SpotifyPlayer (Web API, Premium)
```

| Gesto | Ação |
|---|---|
| ✊ punho | play / pause |
| ✌️ paz | próxima |
| ☝️ indicador | anterior |
| ✋ mão aberta | altura da mão = volume |

## Instalação (uma vez)

1. Python **3.11** (o MediaPipe falha em versões muito novas).
2. Nesta pasta:
   ```
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Ollama: instale em ollama.com e rode `ollama pull qwen3:1.7b`.

## Passo a passo

1. **Coletar gestos:** `python coletar_gestos.py`
   Aperte 1–4 para gravar 250 exemplos de cada gesto. Durante a gravação, mexa a mão (perto/longe, inclinada, as duas mãos). Dá pra gravar mais de uma rodada por gesto.
2. **Treinar:** `python treinar_gestos.py`
   Gera o modelo e, em `resultados/`, a matriz de confusão, a curva de treino e `metricas.txt` (vão pro banner).
3. **Testar o SLM sozinho:** `python slm.py`
4. **Rodar:** `python app.py`
   Faça os gestos na janela da webcam e digite pedidos no terminal ("algo pra treinar", "uma triste").

## Modo Spotify (opcional, precisa de internet)

1. Crie um app em developer.spotify.com/dashboard, com Redirect URI `http://127.0.0.1:8888/callback` e a Web API marcada.
2. Em `config.py`, preencha `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET` e mude `MODO = "spotify"`.
3. Abra o app do Spotify no PC e toque qualquer coisa (a API precisa de um dispositivo ativo).
4. `python app.py`: na primeira vez abre o navegador para login.

No dia do evento, se a rede cair, volte `MODO = "local"`.

## Músicas novas no modo local

Coloque o MP3 em `../mp3-musics` e adicione uma entrada em `musicas.json` com `id`, `titulo`, `arquivo` e uma `descricao` do clima da música. O SLM escolhe pela descrição.
