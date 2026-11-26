# HandDJ

Controle de música por gestos na webcam (Redes Neurais) + DJ em linguagem natural (SLM local: Qwen3 1.7B via Ollama).
No banner do 5º Workshop de IA (FASOFT/UniRV) o projeto aparece como "DJ de Mão".

## Rodar

```powershell
.\.venv\Scripts\python.exe app_simples.py
```

Um modo só, sem abas. O app começa no **áudio local** (pasta `..\mp3-musics`); a tecla **S** (ou o botão verde no
painel) conecta e desconecta o **Spotify**. Os mesmos gestos valem nos dois; os efeitos de disco só existem no áudio
local, porque a API do Spotify controla o app mas não dá acesso ao som.

## Gestos

| Gesto | Áudio local | Spotify |
|---|---|---|
| ✊ Punho | tape stop / start | play / pause |
| 👉 Apontar pro lado (indicador deitado, ~0,3 s) | → próxima · ← anterior | igual |
| ✋ Desenhar círculos | scratch: a mão vira o disco (1 volta = 1,2 s de música); mão parada ~1 s solta | — |
| ☝️ Indicador arrastando | volume | volume (mixer do Windows) |
| ✌️ Paz arrastando | pitch 0,7–1,3 (trava no 1,00x) · toque rápido = 1,00x | — |
| 👌 Pinça subindo | tensão → soltou = DROP | — |
| 👍 Joinha | — | o DJ põe músicas parecidas logo depois da atual |

Cada gesto só dispara depois de ~0,35 s firme (o anel na mão enche) e não repete enquanto você segura.
Só um movimento por vez (volume, pitch, scratch e pinça não se misturam). A palma aberta é só do scratch.
Apontar funciona sem retreinar a rede: com o dedo na horizontal, o app gira os pontos da mão até o dedo ficar
em pé e pergunta à rede se é o indicador (deitado, a rede sozinha confundia com punho ou paz).

## Teclado

H ajuda · C configurações (efeitos visuais, pontos da mão, espectro) · M mini player · S Spotify ·
Enter pedido ao DJ (Spotify) · L limpar fila (Spotify) · ← → faixas · + − volume · R pitch normal ·
D diagnóstico (gesto, apontar, círculo) · F tela cheia · Q sair. Os atalhos do rodapé do painel também são clicáveis.

## Spotify

- Volume e play/pause/próxima são locais (mixer do Windows e teclas de mídia): instantâneos, sem limite da API.
- A Web API só é usada para ler a música atual e para a fila do DJ.
- **Joinha**: as recomendações entram na fila do usuário, então tocam logo depois da atual, sem reiniciar a música
  nem tirar da pausa. Se ainda houver recomendações antigas do DJ na fila, elas saem antes (as novas tocam primeiro).
- **Limpar** (botão ao lado de "A seguir" ou tecla L): tira da fila as músicas do DJ que ainda não tocaram.
  A atual continua no mesmo ponto e no mesmo estado. A API não tem "limpar fila": o app pula essas músicas com o
  Spotify mudo e volta. Músicas que você adicionou à mão no Spotify não dá pra distinguir da playlist, então ficam.
- **Pedido ao DJ** (Enter): uma vibe ("algo calmo pra estudar") monta uma fila nova. Se o pedido citar uma música
  ("músicas como stick season - noah kahan" ou "tipo Runaway de Kanye West"), ela toca primeiro e depois vêm parecidas.

Configuração: crie um app em developer.spotify.com/dashboard (Redirect URI `http://127.0.0.1:8888/callback`) e
preencha as chaves em `config.py`. Na primeira conexão o navegador abre para login (o token fica em `.cache`).
Precisa de Premium e do app do Spotify aberto e tocando no PC. **Nunca commitar `config.py` nem `.cache`.**

## DJ ancorado em dados (SLM + base aberta)

O Qwen3 1.7B, sozinho, inventa músicas. Por isso ele **não cria músicas**: só traduz o pedido em parâmetros e escolhe
entre candidatas **reais** recuperadas de uma base aberta (RAG).

- Base: `dados/spotify_tracks.parquet` (spotify-tracks-dataset, maharshipandya, Hugging Face): ~114 mil faixas,
  114 gêneros, atributos de áudio e o ID do Spotify. Após limpeza: 72.394 faixas.
- `recomendador.py`: padroniza os atributos e ajusta um k-NN (sklearn), salvo em `modelos/recomendador.joblib`
  (`python recomendador.py` refaz).
- Pedido livre: SLM → JSON com gêneros + energia/dança/valência/acústico → busca na base → SLM escolhe 6 e comenta.
- 👍 "mais como essa": acha a música na base (ID, título+artista ou artista) → vizinhas que compartilham gênero →
  SLM escolhe. Se não achar, os nomes de playlists públicas onde a música aparece viram pistas de gênero.
- `python avaliar_slm.py`: **sem base, 38% das sugestões existiam (21/55); ancorado, 100% (60/60)**.

## Arquitetura

```
Webcam → MediaPipe Hands (complexidade 1) → 21 pontos (x,y,z) → normalização (63 features)
       → MLP treinada por mim (63→64→32→5, ReLU, softmax) → gesto → regras (gatilho, arrasto, círculo, swipe)
       → Player

Pedido / joinha → Qwen3 1.7B (Ollama, local, JSON) + k-NN na base aberta → faixas reais → Player

Player = LocalPlayer (motor de áudio próprio: pitch, scratch, tape stop, drop)  ou  SpotifyPlayer
```

Rede de gestos: 5 classes (aberta, indicador, joinha, paz, punho), 3.750 amostras, **97,9% de acurácia** no teste
(matriz de confusão e curva em `resultados/`).

## Arquivos

| Arquivo | Papel |
|---|---|
| `app_simples.py` | app da demo: câmera, regras dos gestos, painel, mini player, ajuda e config |
| `maos.py` | MediaPipe Hands e features |
| `coletar_gestos.py` / `treinar_gestos.py` | coleta (teclas 1–5, 250 exemplos por vez) e treino do MLP |
| `audio.py` | motor de áudio local (pitch, scratch, tape stop/start, tensão, drop) |
| `players.py` | `LocalPlayer` e `SpotifyPlayer` |
| `slm.py` | DJ: interpretar pedido, montar fila, parecidas, música citada |
| `recomendador.py` | k-NN sobre a base aberta |
| `festa.py`, `ui.py` | luzes reativas à batida e desenho da interface |
| `avaliar_slm.py` | avaliação do SLM com e sem base |
| `app.py` | versão experimental antiga ("flow"), não é a da demo |

## Instalação (uma vez)

1. Python **3.11** (o `mediapipe==0.10.21` não instala nas versões novas).
2. Nesta pasta:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
3. Ollama: instale em ollama.com e rode `ollama pull qwen3:1.7b`.
4. Músicas locais: jogue os arquivos em `..\mp3-musics`. `musicas.json` é opcional (descrição do clima de cada uma).

No console do Windows, rode scripts de teste com `$env:PYTHONIOENCODING="utf-8"`.
