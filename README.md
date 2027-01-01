# 🔧 MaintiDoc — RAG multimodal agentique (Partie I)

Assistant documentaire pour techniciens de maintenance : il indexe un PDF (texte, **tableaux**, **images**),
répond aux questions avec des **références vérifiables** (document + page), et orchestre ses recherches
avec un **agent LangChain**. Le système ne pilote aucun équipement et ne remplace pas un technicien habilité.

> Projet intégrateur IA générative multimodale et agentique — Étape 1 : RAG agentique multimodal.
> Document de démonstration : *Attention Is All You Need* (`data/pdfs/`).

## Architecture

```
                 ┌──────────── INDEXATION ────────────────────────────────────────────┐
PDF ──► LlamaIndex PyMuPDFReader ──► texte/page ──► SentenceSplitter ──► BGE-M3 ─┐
    ──► PyMuPDF find_tables ──► tableaux Markdown + légende ──────────► BGE-M3 ─┤──► PGVector  data_text_chunks (1024d)
    ──► PyMuPDF images + figures vectorielles ──► Qwen2.5-VL (description) ► BGE-M3 ─┘
                                              └──► CLIP ViT-B/32 (vecteur image) ──► PGVector  data_image_chunks (512d)
                 └─────────────────────────────────────────────────────────────────────┘

Streamlit ──► Agent LangChain (Qwen2.5 via Ollama, tool-calling)
                 ├─ recherche_documentaire  (texte + tableaux + descriptions, BGE-M3)
                 ├─ recherche_tableaux      (filtre metadata type=table)
                 ├─ recherche_images        (CLIP texte → image)
                 └─ recherche_par_image     (CLIP image → image, photo du technicien)
          ──► réponse sourcée [document, p.N] + sources affichées (texte, tableaux, images)
```

## Correspondance avec le cahier des charges

| # | Exigence | Implémentation |
|---|----------|----------------|
| 1 | PDF texte + images + tableaux | `data/pdfs/attention_is_all_you_need.pdf` (ou tout PDF chargé dans l'UI) |
| 2 | LlamaIndex + embeddings open source + PGVector | `maintidoc/ingestion.py`, `maintidoc/store.py` — `PyMuPDFReader`, `SentenceSplitter`, `HuggingFaceEmbedding(BAAI/bge-m3)`, `PGVectorStore` (HNSW cosine) |
| 3 | CLIP + descriptions d'images indexées | `maintidoc/models.py` — CLIP `clip-ViT-B-32` (table image dédiée) + description VLM `qwen2.5vl` indexée dans la table texte |
| 4 | Pipeline RAG + Qwen via Ollama | `maintidoc/rag.py` — récupération texte + images → prompt sourcé → Qwen2.5 |
| 5 | Interface Streamlit | `app.py` — chargement PDF, indexation avec progression, chat, sources (avec images) |
| 6 | Orchestration agentique LangChain | `maintidoc/agent.py` — `create_tool_calling_agent` + 4 outils, historique limité aux 6 derniers échanges |

## Installation

Prérequis : Python 3.10+, Docker, [Ollama](https://ollama.com).

```bash
git clone https://github.com/yassineabouhassan77-crypto/maintidoc.git && cd maintidoc
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

docker compose up -d                 # PostgreSQL 16 + pgvector
ollama pull qwen3.5:4b               # LLM (tool-calling et réponses structurées, tient dans 4 Go de VRAM)
ollama pull qwen2.5vl:7b             # VLM pour décrire les images (optionnel : sinon description de repli)
```

> Machine modeste : `VLM_MODEL=llava:7b` ou `--no-caption`,
> `TEXT_EMBED_MODEL=BAAI/bge-small-en-v1.5` + `TEXT_EMBED_DIM=384` dans `.env`.

## Utilisation

```bash
# Interface (poser une question est libre ; indexer demande une connexion)
python scripts/seed_maintenance.py
python scripts/set_password.py "S. Moreau"
streamlit run app.py

# Ou en ligne de commande
python scripts/ingest.py data/pdfs/attention_is_all_you_need.pdf --reset
python scripts/ask.py "Quel score BLEU obtient le Transformer (big) en EN-DE ?"
python scripts/ask.py "Décris la figure de l'architecture du Transformer"
python scripts/ask.py "Qu'est-ce que le multi-head attention ?" --simple
```

Vérifier la base :
```bash
docker exec -it maintidoc-pg psql -U maintidoc -c "SELECT metadata_->>'type' t, count(*) FROM data_text_chunks GROUP BY t;"
```

## Étape 2 : recherche multilingue, reranker et évaluation

La recherche vectorielle propose 30 passages, puis un reranker (cross-encoder) lit la question avec chacun d'eux et
garde les 5 meilleurs. Il classe aussi les figures, d'après leur description. Réglages dans `.env` :
`RERANKER_MODEL` (vide = désactivé) et `RERANK_CANDIDATES`.

Mesures sur 60 questions en français (`data/eval/questions.jsonl`), au niveau de la page :

| Recherche | nDCG@5 | MRR@10 | Bonne page dans le top 5 |
|---|---|---|---|
| `bge-small-en-v1.5` seul | 0,367 | 0,363 | 45 % |
| `multilingual-e5-small` seul | 0,429 | 0,428 | 55 % |
| e5 + reranker public, 30 candidats | 0,720 | 0,708 | 82 % |
| e5 + reranker fine-tuné, 30 candidats | 0,769 | 0,764 | 83 % |
| **idem, avec les tableaux reconstruits (version actuelle)** | **0,786** | **0,789** | **87 %** |

Le gain du reranker est net ; celui du fine-tuning n'est pas statistiquement prouvé avec 60 questions
(détails et limites dans la [note technique](docs/note_technique.md)).

```bash
python scripts/evaluate.py --candidates 30 --reranker cross-encoder/mmarco-mMiniLMv2-L12-H384-v1

# Facultatif : fine-tuner le reranker (GPU conseillé), puis RERANKER_MODEL=models/reranker-maintidoc
python scripts/build_rerank_data.py --llm qwen3.5:4b
python scripts/train_reranker.py
python scripts/evaluate.py --candidates 30 --reranker models/reranker-maintidoc
```

**Réponses structurées (Pydantic).** Le LLM ne rédige pas les citations : il donne le numéro d'une source et l'extrait
exact qui justifie chaque point. Le code ajoute le document et la page, puis vérifie que l'extrait figure bien dans la
source ; sinon, le point est marqué « à vérifier ». Si rien ne répond, l'application le dit. Sur les 60 questions :

| | Correctes | « Information absente » | Fausses |
|---|---|---|---|
| Avant : `qwen3-vl:2b-instruct`, texte libre | 39 | 0 | 21 |
| Puis : `qwen3.5:4b`, réponse structurée | 42 | 8 | 10 |
| **Puis : tableaux reconstruits (version actuelle)** | **45** | **6** | **9** |

Les manuels constructeurs, les questions d'entraînement et le modèle fine-tuné ne sont pas versionnés.

## Étape 3 : serveur MCP et orchestration LangGraph

```
analyser ─┬─► documentation (rag_multimodal) ────────┐
          ├─► historique    (get_equipment_history) ─┼─► synthetiser
          ├─► tickets       (get_open_tickets) ──────┘
          └─► rediger ─► approuver (pause humaine) ─► creer (create_ticket)
```

Dans `.env`, renseigner `APPROVAL_SECRET` (commande de génération dans `.env.example`), puis :

```bash
python scripts/seed_maintenance.py     # tables + données de démo (6 machines avec historique, 1 neuve)
python -m maintidoc.mcp_server         # serveur MCP : http://127.0.0.1:8765/mcp

# dans un autre terminal
python scripts/assistant.py "Fais le point sur CNV-02"
python scripts/assistant.py "Ouvre un ticket pour CMP-03 : fuite d'huile" --user "S. Moreau"
```

Le même assistant est disponible dans l'interface (`streamlit run app.py`), mode **Assistant maintenance
(LangGraph + MCP)**, avec les boutons Approuver / Refuser.

**Création de ticket** : le graphe s'arrête et affiche le contenu exact ; rien n'est créé sans l'accord d'un humain.
L'accord produit un jeton signé, valable 15 minutes, lié à ce contenu et à cet utilisateur. Le serveur MCP vérifie
le jeton et le rôle, et une demande répétée ne crée pas de doublon.

> Le serveur MCP n'a pas de connexion : il n'écoute donc que sur `127.0.0.1`. La personne qui approuve, elle, doit se
> connecter (étape 4).

## Étape 4 : connexion, API REST, bot Telegram, Docker et sécurité

```bash
python scripts/seed_maintenance.py          # ajoute les tables de connexion, sans toucher aux données existantes
python scripts/set_password.py "S. Moreau"  # sans mot de passe, un utilisateur ne peut pas se connecter
python -m maintidoc.mcp_server              # terminal 1
python -m maintidoc.api                     # terminal 2 : http://127.0.0.1:8000/docs
```

| Requête | Rôle |
|---|---|
| `POST /login`, `POST /logout`, `GET /moi` | Session de 12 h, jeton à envoyer dans `Authorization: Bearer …` |
| `POST /codes`, `POST /login/code` | Code à usage unique (5 min) pour relier le bot sans mot de passe |
| `POST /questions` | Question, avec photo JPEG/PNG facultative. Réponse, ou ticket à valider |
| `POST /tickets/{demande_id}/decision` | `{"approuve": true}` ou `false`, par la personne qui a fait la demande |

- Mots de passe hachés (scrypt), jetons de session et d'approbation stockés sous forme d'empreintes, blocage de 15 min
  après 5 échecs, sessions fermées quand le mot de passe change.
- L'approbateur d'un ticket est la personne connectée, jamais un nom envoyé dans la requête.
- L'interface Streamlit utilise la même connexion : obligatoire pour l'assistant maintenance, pour indexer (technicien ou
  responsable) et pour vider l'index (responsable). Poser une question sur les documents reste libre, donc
  `.streamlit/config.toml` limite l'interface à ce PC.
- L'API doit tourner en un seul processus, et sans HTTPS elle ne doit pas être exposée sur un réseau.

### Bot Telegram

1. Créer un bot avec [@BotFather](https://t.me/BotFather) (`/newbot`) et mettre son jeton dans `.env` : `TELEGRAM_BOT_TOKEN=…`
2. Lancer le serveur MCP, l'API, puis `python -m maintidoc.telegram_bot`
3. Dans l'interface, mode Assistant maintenance, une fois connecté : **Code pour Telegram**, puis envoyer ce code au bot

Le bot répond en conversation privée seulement, accepte les photos, et affiche les boutons Approuver / Refuser pour un
ticket. Le mot de passe ne passe jamais par Telegram ; les questions, photos et réponses, si : ne pas l'utiliser pour des
documents confidentiels. Les comptes sont à relier de nouveau après 12 h ou un redémarrage du bot.

### Application complète avec Docker

```bash
docker compose --profile app up -d --build                 # interface http://localhost:8501, API http://localhost:8000/docs
docker compose --profile app --profile telegram up -d      # avec le bot
docker compose --profile app exec mcp python scripts/seed_maintenance.py
docker compose --profile app exec api python scripts/set_password.py "S. Moreau"
```

Ollama reste sur la machine, pour utiliser le GPU. Prévoir 4 Go d'espace pour l'image et 1 à 2 Go pour les modèles,
téléchargés au premier démarrage. Les ports ne sont ouverts que sur `127.0.0.1`, le serveur MCP n'est pas publié, les
conteneurs tournent sans privilèges, et le bot ne reçoit ni les accès à la base ni le secret d'approbation.

### Tests

```bash
pytest            # connexion, API, interface, bot, tickets (base Docker jetable, sans Ollama)
pytest -m llm     # instructions cachées dans un manuel, un ticket ou une question (vrai LLM)
```

La première commande est aussi lancée par GitHub à chaque envoi (`.github/workflows/tests.yml`).

## Captures d'écran

Exécution locale avec la version actuelle : `qwen3.5:4b` (réponses), `qwen3-vl:2b-instruct` (images),
`intfloat/multilingual-e5-small` (384 d) et le reranker fine-tuné. Base de démonstration : seul l'article
« Attention is all you need » est indexé ; les équipements, les noms et les tickets sont fictifs.

**Connexion** — poser une question est libre ; indexer un manuel ou gérer les tickets demande une connexion

![Connexion](docs/screenshots/01_connexion.png)

**Indexation du PDF** — 31 passages, 5 passages de tableaux, 3 images indexés dans PGVector (exigences 1, 2, 5)

![Indexation terminée](docs/screenshots/02_indexation.png)

**Question sur un tableau** — « Quel score BLEU obtient le Transformer (big) en EN-FR ? » → 41.0, avec la page et l'extrait exact du tableau (exigences 1, 4, 6)

![Question tableau](docs/screenshots/03_tableau.png)

**Question sur une figure** — « Décris la figure de l'architecture du Transformer. » → la source affiche l'image et sa description VLM (exigence 3)

![Question figure](docs/screenshots/04_image.png)

**Question hors document** — « Quelle est la température de l'eau du radiateur ? » → le système indique que l'information est absente, sans inventer (exigence 4)

![Question hors document](docs/screenshots/06_hors_doc.png)

**Mode RAG simple** — score BLEU en EN-DE, pipeline sans agent : 28.4, justifié par deux extraits (exigences 4 et 6)

![RAG simple](docs/screenshots/07_rag_simple.png)

**Assistant maintenance** — « Fais le point sur CNV-02 » : résumé, puis les données de la base telles quelles (étape 3)

![Assistant maintenance](docs/screenshots/08_assistant.png)

**Création d'un ticket** — rien n'est écrit dans la base avant l'accord de l'utilisateur (étape 3)

![Ticket à valider](docs/screenshots/09_ticket_a_valider.png)

![Ticket créé](docs/screenshots/10_ticket_cree.png)

**Contenu de PGVector** (même base de démonstration)

```
$ docker exec maintidoc-pg psql -U maintidoc -c "SELECT metadata_->>'type' t, count(*) FROM data_text_chunks_e5 GROUP BY t;"
   t   | count
-------+-------
 text  |    31
 table |     5
 image |     3

$ docker exec maintidoc-pg psql -U maintidoc -c "SELECT count(*) AS images_clip FROM data_image_chunks_v2;"
 images_clip
-------------
           3
```

> Quand l'agent ne trouve rien ou n'appelle pas ses outils, le garde-fou de `maintidoc/agent.py` relance une
> recherche documentaire (affiché `recherche_documentaire (forcée)`) avant de répondre.

## Structure

```
maintidoc/
├── app.py                 # Interface Streamlit
├── maintidoc/
│   ├── config.py          # Paramètres (.env)
│   ├── models.py          # Embeddings, reranker, CLIP, Ollama (LLM + VLM captioning)
│   ├── store.py           # PGVectorStore (texte / images)
│   ├── ingestion.py       # Extraction texte/tableaux/images + indexation
│   ├── retrieval.py       # Recherche texte, filtrée, texte→image, image→image, reclassement
│   ├── answers.py         # Réponses structurées Pydantic, extraits vérifiés
│   ├── rag.py             # RAG simple
│   ├── agent.py           # Agent LangChain + outils
│   ├── maintenance.py     # Équipements, interventions, tickets (PostgreSQL)
│   ├── approvals.py       # Jetons d'approbation signés
│   ├── auth.py            # Mots de passe et sessions
│   ├── api.py             # API REST (FastAPI)
│   ├── photos.py          # Vérification et réencodage des photos
│   ├── injection.py       # Phrases adressées à une IA, retirées avant le LLM
│   ├── telegram_bot.py    # Bot Telegram (client de l'API)
│   ├── mcp_server.py      # Serveur MCP (4 outils)
│   └── graph.py           # Graphe LangGraph + validation humaine
├── scripts/ingest.py, ask.py, seed_maintenance.py, approve_ticket.py, assistant.py, set_password.py
├── tests/                 # Connexion, API, interface, bot, tickets, injections
├── scripts/evaluate.py, build_rerank_data.py, train_reranker.py   # Étape 2
├── data/eval/questions.jsonl   # 60 questions de test avec pages attendues
├── Dockerfile, docker-compose.yml   # Base seule, ou application complète (profils app, telegram, ollama)
└── docs/note_technique.md # Modèles, outils, limites, exemples Q/R
```

