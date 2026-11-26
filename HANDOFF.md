# HANDOFF — HandDJ (banner: "DJ de Mão")

Trabalho final conjunto de **Redes Neurais + TES II (Small Language Models)**, UniRV, 8º período. Individual (Marques).
Apresentação no **5º Workshop de IA da FASOFT/UniRV em 30/11/2026**. O banner já está pronto (falta imprimir); ele é genérico, então mudanças no app não o invalidam.

App de desktop que controla música por **gestos na webcam**. A rede neural (MLP) reconhece a pose da mão a partir dos landmarks do MediaPipe. Um **SLM local** (Qwen3 1.7B via Ollama) faz o papel de DJ e recomenda músicas reais, ancorado numa base aberta. Tudo em Python, com UI desenhada em OpenCV + PIL.

---

## 1. Como rodar

```powershell
cd "D:\Documentos\UNIVERSIDADE\UNIRV\N3 - REDES NEURAIS + TES II\dj-de-mao"
.\.venv\Scripts\python.exe app_simples.py
```
- `.venv` = **Python 3.11**. O Python padrão do PC é o 3.14, onde o `mediapipe==0.10.21` não instala.
- Dependências fixadas: `mediapipe==0.10.21`, `numpy<2`, `pyarrow==17.0.0` (versões novas exigem numpy 2). Ver `requirements.txt`.
- Ollama precisa estar rodando com `qwen3:1.7b`.
- Spotify: chaves em `config.py`, token em `.cache`. **Nunca commitar nem imprimir esses dois arquivos.**
- Músicas locais: `..\mp3-musics` (lidas automaticamente; `musicas.json` é opcional). Alguns ".mp3" são M4A renomeados e são decodificados via `imageio-ffmpeg`.
- O console do Windows é cp1252: rode scripts com `$env:PYTHONIOENCODING="utf-8"`.
- **Não há git.** Recomendado: `git init` com `.gitignore` cobrindo `.venv/`, `.cache`, `config.py`, `config.backup.py`, `dados/`, `__pycache__/`, `_*.py`, `_*.png`, `_*.txt`.

## 2. Arquivos

| Arquivo | Papel |
|---|---|
| `app_simples.py` | **App da demo.** Loop da câmera, regras dos gestos, UI (barra de gestos, painel lateral, mini player, overlays de ajuda/config). |
| `maos.py` | MediaPipe Hands (complexity 1), `features()` (63 valores normalizados), `abrir_camera` (DSHOW/MJPG), `na_borda`. |
| `coletar_gestos.py` / `treinar_gestos.py` | Coleta e treino do MLP sklearn 63→64→32→5 (aberta, indicador, joinha, paz, punho). 3.750 amostras, 97,9% de acurácia. Modelo em `modelos/`. |
| `audio.py` | `MotorAudio` próprio (sounddevice + miniaudio). Leitura com taxa variável (pitch, tape stop/start, **scratch por posição**), tensão (passa-alta + ruído), drop (grave). `efeitos=False` é o caminho usado pelo app. |
| `players.py` | `LocalPlayer` (fila = catálogo local em loop) e `SpotifyPlayer`. No Spotify: volume via pycaw (mixer do Windows, sessão Spotify.exe), play/pause/próxima via teclas de mídia, Web API só para fila/DJ. |
| `slm.py` | DJ: `interpretar` (pedido → JSON de gêneros + energia/dança/valência/acústico), `montar_fila` (pedido livre), `parecidas` ("mais como essa"). Chama o Ollama com `format: json` e `think: False`. |
| `recomendador.py` | RAG/k-NN sobre `dados/spotify_tracks.parquet` (dataset aberto maharshipandya/spotify-tracks-dataset, 114k faixas → 72.394). `semente`, `parecidas`, `por_parametros`, `generos_por_texto` (PALAVRAS_GENERO: piseiro→forró, funk, sertanejo…). |
| `festa.py` | Luzes reativas à batida (loopback WASAPI via PyAudioWPatch), qualidade 0/1/2. |
| `ui.py` | Fontes Segoe UI, cores, capas, `espectro`, `_cortar`/`_quebrar`. |
| `avaliar_slm.py` | Avaliação do SLM: sem base, só 38% das músicas sugeridas existiam; ancorado, 100%. Resultado em `resultados/`. Usado no pitch. |
| `app.py` | Versão experimental antiga ("flow"). **Não é a da demo**, não mexer. |
| `icones/*.png` | Ícones dos gestos (feitos pelo Marques) + `spotify.png`. |
| `_smoke.py`, `_diag.py`, `_prev_*.png`, `_err.txt`, `_out.txt` | Lixo de testes; pode apagar. |

## 3. Gestos (um modo só, sem abas)

| Gesto | Áudio local | Spotify |
|---|---|---|
| ✊ Punho | tape stop / start | play/pause |
| ✋ Passar a mão | próxima / anterior | igual |
| ✋ Desenhar círculos | scratch: depois de iniciado, o ângulo da mão = posição da música (1 volta = 1,2 s); mão parada 0,8 s solta | — |
| ☝️ Indicador arrastando | volume | igual |
| ✌️ Paz arrastando | pitch 0.7–1.3 com trava larga no 1.00x · toque rápido = 1.00x | — |
| 👌 Pinça subindo | tensão → soltou = DROP | — |
| 👍 Joinha | — | DJ: músicas parecidas logo depois da atual |

Regras importantes, que já resolveram bugs reais:
- **Gatilho**: dispara após 0,35 s firme, só re-dispara após 0,6 s sem o gesto, 1,2 s de cooldown.
- **Um movimento por vez** (`modo` ∈ indicador|paz|giro|pinca): enquanto um está ativo, os outros ficam bloqueados. Ao terminar, há folga de 0,45 s (1,0 s depois do drop, porque a mão abre e parecia scratch). O histórico de movimento é zerado.
- No arrasto, se a rede "piscar" o outro gesto (indicador↔paz), continua o que começou.
- Scratch e swipe só valem com **mão aberta** (classe `aberta` vista nos últimos 0,3 s e nenhum outro gesto nos últimos 0,5 s). Swipe exige trajeto reto (`reto > 0.88`).
- Teclas: H ajuda · C config · M mini · S Spotify on/off · Enter pedido ao DJ (só Spotify) · ← → · + − · R pitch normal · D diagnóstico · F tela cheia · Q sair.

## 4. Restrições do Spotify (app em Development Mode) — não "descobrir" de novo
- Sem gêneros de artista; `playlist_items` dá 403; **tracks em lote dá 403** (usar `sp.track` um por um); `recommendations`/`audio-features` indisponíveis.
- Busca de playlists funciona: os nomes das playlists viram dica de gênero (`enriquecer`).
- `add_to_queue` funciona, mas **só adiciona no fim da fila do usuário**. **Não existe API pra reordenar nem limpar a fila.**
- A **fila do usuário toca antes do contexto**. Itens adicionados com `add_to_queue` ficam lá mesmo se o contexto mudar.
- `GET /me/player/queue` às vezes devolve itens repetidos ou de autoplay preenchendo até ~20.
- Volume pela Web API tomava 429. Por isso o volume é local (pycaw). pycaw/COM só funciona na thread principal: o app usa a flag `SpotifyPlayer.mudo`, aplicada em `controle()` a cada quadro.

## 5. PEDIDOS ABERTOS (prioridade nesta ordem)

### 5.1 Fila do Spotify bagunçada no joinha / Limpar (BUG)
Sintomas relatados:
- Joinha em "Vai Matar Papai": aparecem ~20 músicas na fila do Spotify; depois some tudo e ficam 6.
- A música atual pausa e volta.
- "Limpar" dá play na música atual mesmo se estava pausada.

Causa provável (`players.py`, `SpotifyPlayer.definir_fila` e `_limpar_sobras`):
- Para pôr as recomendações logo depois da atual, o código faz `start_playback(uris=[atual]+recs, position_ms=progresso)`. Isso **reinicia** a reprodução (o pause/volta) e sempre dá play.
- Em seguida, `_limpar_sobras` lê `queue()`. Se a próxima esperada não está lá (o `queue()` vem preenchido/repetido), ele pula até 30 faixas mudo e chama `start_playback` de novo.

Direção sugerida (avaliar):
- Com a fila do usuário vazia, **`add_to_queue` já coloca as recomendações logo depois da atual**, sem reiniciar nada, porque a fila do usuário toca antes do contexto. Preferir isso.
- Só recorrer ao "pular mudo + restaurar" quando houver sobras de verdade (itens da fila do usuário que não são recomendações nossas). Usar a lista `self.recentes` / `self._nossas` para distinguir.
- Nunca pular mais que o necessário. Se `queue()` for ambíguo, não pular.
- Preservar o estado de pausa: se `is_playing` era False, terminar com `pause_playback()`.
- Recomendações novas de um joinha devem tocar antes das recomendações antigas (pedido do Marques). Se isso exigir limpar, limpar só as nossas antigas.
- "Limpar" deve só limpar: não dar play, não reiniciar a música.

### 5.2 Atalho `L` = Limpar fila (Spotify)
Adicionar ao teclado e ao rodapé de atalhos do painel. No modo local, `L` hoje alterna a qualidade visual: mover isso só para o overlay Config.

### 5.3 Selo "Spotify conectado" no painel lateral
No modo Spotify, mostrar o ícone `icones/spotify.png` com "Spotify conectado" (e talvez o nome do dispositivo ativo) no cabeçalho ou acima da fila, além da etiqueta verde atual.

### 5.4 Campo de pedido ao DJ que cresce com o texto
Hoje é uma linha fixa que corta o texto (`painel()` → `campo`). Deve quebrar em até 3–4 linhas, crescendo para cima, empurrando a mensagem do DJ. Hoje o limite é de 80 caracteres; pode subir para ~160.

### 5.5 Pedido de música específica
Ex.: "músicas como stick season - noah kahan". Esperado: tocar **a própria música primeiro** e depois similares.
- Detectar um título/artista no pedido: padrão "X - Y", "como X", "tipo X de Y", ou pedir ao SLM um campo `musica_citada`.
- Buscar no Spotify (`search type=track`) e usar a faixa como primeira da lista.
- Similares: `rec.semente(...)` se a faixa estiver no dataset (o dataset é de ~2022 e pode não ter). Senão, usar as dicas de playlists (`enriquecer`) + `generos_por_texto` + `interpretar` → `por_parametros`, como já faz `slm.parecidas`.
- Excluir a própria música e os `recentes` das similares.

### 5.6 Dívidas menores
- `README.md` descreve a versão antiga com abas: atualizar.
- Rodar `testar_tudo.py`: os testes passam individualmente, mas a execução completa já crashou em silêncio. Investigar.
- O "mais como essa" leva ~11 s na primeira chamada (o Ollama carrega o modelo). Dá pra pré-aquecer o modelo ao conectar o Spotify.

## 6. Como trabalhar neste projeto
- O Marques prefere **simples e que funcione**. Não adicionar efeitos ou features que ele não pediu; ele já rejeitou uma versão cheia de efeitos ("flow").
- Faltam 5 dias pra exposição: **não refatorar a arquitetura**. Mudanças pequenas e testáveis.
- Testes sem câmera: importar `app_simples` e chamar `painel(...)`, `barra_gestos(...)`, `medir_circulo`, `medir_swipe`, `Gatilho`, `pitch_de`. Renderizar para PNG com frame sintético. Para o áudio, `LocalPlayer` com `motor.volume=0` e checagem de `motor.posf`/`motor.nivel`.
- **Nunca** salvar ou enviar screenshot/frame da câmera (aparece o rosto do Marques). Os gestos reais ele testa com a própria mão; para diagnóstico ele usa a tecla **D**.
- Para testar o Spotify é preciso o app aberto e tocando no PC. Mexer na fila afeta a conta real: avisar antes.
- Commits: **sem atribuição do Claude** (sem Co-Authored-By, sem "Generated with").
- Idioma: português (código e comentários já estão em português, sem acento nos identificadores).
