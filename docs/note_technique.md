# Note technique — MaintiDoc, Partie I : RAG multimodal agentique

## 1. Objectif
Application de question-réponse sur un PDF contenant texte, images et tableaux, avec indexation
multimodale dans PGVector, génération par un LLM open source (Qwen via Ollama) et orchestration
agentique (LangChain). Document de test : *Attention Is All You Need* (15 pages, 3 tableaux
principaux, figures d'architecture et de multi-head attention).

## 2. Modèles choisis

| Rôle | Modèle | Justification |
|------|--------|---------------|
| Embeddings texte | `BAAI/bge-m3` (1024 d) | Open source, multilingue (FR/EN/AR), bien classé sur MTEB, contexte 8k ; questions en français sur un document anglais |
| Embeddings image | CLIP `clip-ViT-B-32` (512 d) | Espace commun texte/image → recherche texte→image et image→image (photo d'un panneau) |
| Description d'images | `qwen2.5vl:7b` (Ollama) | VLM à poids ouverts ; la description est indexée avec BGE-M3 pour rendre l'image interrogeable en langage naturel |
| LLM / agent | `qwen2.5:7b` (Ollama) | Open source, exécution locale, supporte nativement le *tool-calling* requis par l'agent |

## 3. Outils et pipeline

**Indexation** (`ingestion.py`)
1. Texte : `PyMuPDFReader` (LlamaIndex) → un `Document` par page (métadonnées `source`, `page`, `type=text`)
   → `SentenceSplitter` (512 tokens, chevauchement 64).
2. Tableaux : `page.find_tables()` de PyMuPDF (stratégie *lines* puis *text*) → Markdown, préfixé par la
   légende « Table N: … » trouvée sur la page ; un tableau = un nœud non découpé (`type=table`).
3. Images : images bitmap embarquées (filtrées par taille, dédupliquées par hash) + rendu des figures
   vectorielles (regroupement des tracés de la page). Chaque image reçoit :
   - un vecteur CLIP → table `data_image_chunks` ;
   - une description VLM → table `data_text_chunks` (`type=image`, `image_path`).
4. Stockage : `PGVectorStore` (PostgreSQL 16 + pgvector), index HNSW en distance cosinus,
   métadonnées en JSONB (`metadata_`).

**Recherche** (`retrieval.py`) : recherche sémantique, filtre par type (`FilterOperator.IN`),
CLIP texte→image, CLIP image→image.

**Agent** (`agent.py`) : `create_tool_calling_agent` + `AgentExecutor` (6 itérations max).
Outils : `recherche_documentaire`, `recherche_tableaux`, `recherche_images`, `recherche_par_image`.
L'agent choisit les outils, peut reformuler et relancer, puis répond uniquement à partir des
résultats avec citations `[document, p.N]`. Gestion du contexte : 6 derniers échanges conservés.

**Interface** (`app.py`) : chargement du PDF, indexation avec barre de progression, statistiques,
choix agent / RAG simple, photo jointe, affichage des outils appelés et des sources (avec images).

## 4. Exemples de questions / réponses attendues

| Question | Outil(s) attendu(s) | Élément de réponse (source) |
|----------|--------------------|-----------------------------|
| Quel score BLEU obtient le Transformer (big) en EN-DE ? | `recherche_tableaux` | 28.4 BLEU [Table 2, p.8] |
| Combien de têtes d'attention dans le modèle de base ? | `recherche_documentaire` | h = 8 têtes, d_k = d_v = 64 [p.5] |
| Décris la figure de l'architecture du Transformer. | `recherche_images` | Encodeur/décodeur empilés N=6, multi-head attention, add & norm, feed-forward [Figure 1, p.3] |
| Pourquoi la self-attention plutôt que les RNN ? | `recherche_documentaire` + `recherche_tableaux` | Complexité, parallélisation O(1) opérations séquentielles, longueur de chemin [Table 1, p.6] |
| Quel optimiseur et quel learning rate schedule ? | `recherche_documentaire` | Adam β1=0.9, β2=0.98, warmup 4000 steps [p.7] |
| Quelle est la température de l'eau du radiateur ? | `recherche_documentaire` | « Information absente du document » (pas d'hallucination) |

### Résultats observés (exécution locale)

Configuration : `qwen3-vl:2b-instruct` (LLM + VLM), `BAAI/bge-small-en-v1.5` (384 d), CLIP ViT-B/32.
Index : 23 passages, 3 tableaux, 3 images (+ 3 vecteurs CLIP).

| Question | Résultat obtenu | Capture |
|----------|-----------------|---------|
| Score BLEU Transformer (big) EN-DE | 28.4 BLEU, cité [p.8, table] — correct | `screenshots/03_tableau.png` |
| Figure de l'architecture | Image retrouvée [p.4, image] et décrite ; description partielle | `screenshots/04_image.png` |
| Température de l'eau du radiateur | « Aucune information dans le contexte » — pas d'hallucination | `screenshots/06_hors_doc.png` |
| Score BLEU, mode RAG simple | 28.4 BLEU, mêmes sources | `screenshots/07_rag_simple.png` |

![Indexation](screenshots/02_indexation.png)
![Question tableau](screenshots/03_tableau.png)
![Question figure](screenshots/04_image.png)
![Question hors document](screenshots/06_hors_doc.png)
![RAG simple](screenshots/07_rag_simple.png)

## 5. Limites
- Avec `qwen3-vl:2b-instruct`, l'agent n'a déclenché aucun outil de lui-même sur les questions testées :
  le garde-fou de `agent.py` a forcé une recherche documentaire (`recherche_documentaire (forcée)`).
  Le routage vers `recherche_tableaux` / `recherche_images` demande un modèle plus grand (ex. `qwen2.5:7b`).
- Le VLM 2B produit des descriptions d'images répétitives (même phrase reprise en boucle).
- Le même défaut touchait les réponses. Mesure sur 3 questions × 3 tirages (part des suites de 8 mots déjà écrites) :
  13 % en moyenne avant, 0 % avec une consigne de 5 phrases maximum et `repeat_penalty=1.05`. Réponses justes : 9/9
  dans les deux cas ; réponses avec citation : 9/9 avant, 8/9 après.
- Extraction des tableaux complexes imparfaite (cellules multi-lignes fusionnées, ex. Table 3) ;
  le texte de la page reste indexé en complément.
- Les figures vectorielles sont détectées par heuristique (densité de tracés) ; une page peut
  produire une figure englobante.
- La qualité des descriptions dépend du VLM ; sans VLM, une description de repli basée sur le texte
  de la page est utilisée (recherche CLIP toujours fonctionnelle).
- CLIP ViT-B/32 est surtout entraîné en anglais : requêtes image en français moins précises
  (piste : CLIP multilingue `clip-ViT-B-32-multilingual-v1`).
- Pas de reranker ni d'évaluation chiffrée (prévu à l'étape 2 : nDCG@5, MRR@10).
- Qwen 7B peut parfois ignorer un outil ou mal formater une citation ; température basse (0.1).
- Pas de contrôle d'accès par document (prévu étapes 3–4).
