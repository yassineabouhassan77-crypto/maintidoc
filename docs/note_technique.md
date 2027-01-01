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
| Embeddings texte, machine légère | `intfloat/multilingual-e5-small` (384 d) | Multilingue et rapide sur CPU ; utilisé pour les mesures de la section 5 |
| Reranker | `mmarco-mMiniLMv2-L12-H384-v1`, public ou fine-tuné | Cross-encoder multilingue (Apache 2.0) ; reclasse les 30 premiers passages |
| Embeddings image | CLIP `clip-ViT-B-32` (512 d) | Espace commun texte/image → recherche texte→image et image→image (photo d'un panneau) |
| Description d'images | `qwen2.5vl:7b` (Ollama) | VLM à poids ouverts ; la description est indexée avec BGE-M3 pour rendre l'image interrogeable en langage naturel |
| LLM / agent | `qwen2.5:7b` (Ollama) | Open source, exécution locale, supporte nativement le *tool-calling* requis par l'agent |

## 3. Outils et pipeline

**Indexation** (`ingestion.py`)
1. Texte : `PyMuPDFReader` (LlamaIndex) → un `Document` par page (métadonnées `source`, `page`, `type=text`)
   → `SentenceSplitter` (512 tokens, chevauchement 64).
2. Tableaux : `page.find_tables()` de PyMuPDF (stratégie *lines* puis *text*), remis en forme (vrai en-tête à la place
   du titre de page, cellules fusionnées, lignes coupées, valeurs empilées) → Markdown, préfixé par la
   légende « Table N: … » trouvée sur la page ; un long tableau est découpé tous les 500 caractères environ, en
   répétant l'en-tête (`type=table`).
3. Images : images bitmap embarquées (filtrées par taille, dédupliquées par hash) + rendu des figures
   vectorielles (regroupement des tracés de la page). Chaque image reçoit :
   - un vecteur CLIP → table `data_image_chunks` ;
   - une description VLM → table `data_text_chunks` (`type=image`, `image_path`).
4. Stockage : `PGVectorStore` (PostgreSQL 16 + pgvector), index HNSW en distance cosinus,
   métadonnées en JSONB (`metadata_`).

**Recherche** (`retrieval.py`) : recherche sémantique, filtre par type (`FilterOperator.IN`),
CLIP texte→image, CLIP image→image. Avec un reranker, les 30 premiers passages sont reclassés ; pour les images,
les candidats viennent des descriptions et de CLIP, puis sont classés d'après leur description.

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

Configuration : `qwen3.5:4b` (réponses), `qwen3-vl:2b-instruct` (images), `intfloat/multilingual-e5-small` (384 d),
CLIP ViT-B/32, reranker fine-tuné. Index de démonstration (l'article seul) : 31 passages, 5 passages de tableaux,
3 images (+ 3 vecteurs CLIP).

| Question | Résultat obtenu | Capture |
|----------|-----------------|---------|
| Score BLEU Transformer (big) EN-FR | 41.0, cité p.8 avec l'extrait du tableau — correct | `screenshots/03_tableau.png` |
| Figure de l'architecture | Bonne figure retrouvée [p.3, image] et affichée avec sa description | `screenshots/04_image.png` |
| Température de l'eau du radiateur | « Les documents indexés ne contiennent pas cette information. » — pas d'hallucination | `screenshots/06_hors_doc.png` |
| Score BLEU EN-DE, mode RAG simple | 28.4, justifié par le tableau p.8 et le résumé p.1 | `screenshots/07_rag_simple.png` |
| Point sur CNV-02 (assistant) | 3 interventions et 1 ticket ouvert, conformes à la base | `screenshots/08_assistant.png` |

![Indexation](screenshots/02_indexation.png)
![Question tableau](screenshots/03_tableau.png)
![Question figure](screenshots/04_image.png)
![Question hors document](screenshots/06_hors_doc.png)
![RAG simple](screenshots/07_rag_simple.png)
![Assistant maintenance](screenshots/08_assistant.png)

## 5. Évaluation de la recherche (étape 2)

**Protocole.** 60 questions en français sur 4 manuels de maintenance (3 en français, 1 en anglais), chacune avec ses pages
attendues. Un résultat compte au niveau de la page. Index : 381 passages, article de démonstration compris.

| Recherche | Candidats | nDCG@5 | MRR@10 | Bonne page dans le top 5 |
|---|---|---|---|---|
| `bge-small-en-v1.5` | – | 0,367 | 0,363 | 45 % |
| `multilingual-e5-small` | – | 0,429 | 0,428 | 55 % |
| e5 + reranker public | 20 | 0,718 | 0,711 | 83 % |
| e5 + reranker public | 30 | 0,720 | 0,708 | 82 % |
| e5 + reranker public | 40 | 0,758 | 0,752 | 82 % |
| e5 + reranker fine-tuné | 20 | 0,742 | 0,751 | 82 % |
| e5 + reranker fine-tuné (réglage retenu) | 30 | 0,769 | 0,764 | 83 % |
| e5 + reranker fine-tuné | 40 | 0,785 | 0,777 | 85 % |
| **idem, 30 candidats, tableaux reconstruits (version actuelle)** | **30** | **0,786** | **0,789** | **87 %** |

**Fine-tuning.** 358 questions écrites par un LLM local (`qwen3.5:4b`) sur 100 pages, sans aucune page du jeu de test ;
négatifs difficiles issus de la recherche réelle ; perte listwise ; 303 questions d'entraînement, 55 de validation.
MRR de validation : 0,820 avant, 0,928 après (époque 2, conservée).

**Lecture des résultats.**
- Le gain du fine-tuning n'est pas statistiquement prouvé : +0,023 de nDCG@5 à 20 candidats, intervalle à 95 %
  [-0,023 ; +0,072] (bootstrap apparié). Le modèle est meilleur sur trois manuels et moins bon sur Tramco (0,766 contre 0,813).
- Le nombre de candidats a été comparé sur les mêmes 60 questions : les scores du réglage retenu sont donc un peu optimistes.
- Tableaux reconstruits : la bonne page est parmi les 30 candidats pour 54 questions au lieu de 51. L'écart de nDCG@5
  (+0,017, intervalle à 95 % [-0,042 ; +0,075]) n'est pas prouvé. L'idée est venue en lisant des erreurs de ce même jeu de
  test : ce gain est donc à confirmer sur de nouvelles questions. L'index compte maintenant 398 passages.
- 30 candidats est un compromis : 2,8 s par recherche sur CPU (médiane), contre environ 3,2 s pour le seul reclassement de 40.
- La quantification int8 a été écartée : 27 % plus rapide seulement, et le classement change.
- Figures : la bonne image est dans le top 3 pour 7 questions sur 8, contre 1 sur 8 avec CLIP seul (petit échantillon).

## 6. Réponses structurées et vérifiables (étape 2)

Schéma Pydantic (`answers.py`) : 0 à 4 points, chacun avec un numéro de source, un extrait recopié et une phrase de réponse.
Le schéma JSON est imposé à Ollama et le numéro de source est limité aux sources fournies. Le document et la page viennent
de l'index, jamais du LLM. L'extrait est recherché dans la source (casse, accents et ponctuation ignorés) ; s'il est
introuvable, le point est affiché avec un avertissement. Si le JSON est inutilisable, l'application revient au texte libre.

**Mesure** sur les 60 questions, avec les mêmes passages retrouvés (mode RAG simple) :

| | Correctes | « Information absente » | Fausses | Temps médian de génération |
|---|---|---|---|---|
| Avant : `qwen3-vl:2b-instruct`, texte libre, passages coupés à 1200 caractères | 39 | 0 | 21 | 4,4 s |
| Après : `qwen3.5:4b`, structuré, passages entiers | 42 | 8 | 10 | 5,4 s |

- Le gain principal est la baisse des réponses fausses (21 → 10), pas le nombre de réponses justes.
- Sur les 8 « information absente », 6 fois la bonne page n'avait pas été retrouvée ; 2 fois elle était fournie et a été manquée.
- Mesure refaite après l'ajout des protections contre les injections (section 7) : mêmes totaux (42 / 8 / 10), avec deux
  réponses corrigées et deux dégradées.
- **Version actuelle, avec les tableaux reconstruits : 45 correctes, 6 « information absente », 9 fausses.** Quatre réponses
  corrigées, une perdue ; 101 extraits sur 105 vérifiés. Même réserve que pour la recherche : le jeu de test a servi à
  trouver le défaut.
- 98 extraits sur 104 ont été retrouvés mot pour mot dans leur source.
- Réponses comparées à la référence par une seule lecture, faite par l'assistant IA de développement, sans aveugle :
  à confirmer par un technicien.
- Trois changements en même temps (modèle, format, longueur des passages) : leur part respective n'est pas mesurée sur
  60 questions. Le format seul ne suffit pas : avec le modèle 2B, le JSON était inutilisable 6 fois sur 15.
- Routage du graphe LangGraph avec `qwen3.5:4b` : 24/24, contre 20/24 avec le modèle 2B.

## 7. Sécurité (étape 4)

| Risque | Protection | Vérification |
|---|---|---|
| Se faire passer pour un autre | Mots de passe scrypt, sessions révocables, blocage après 5 échecs, même message si le nom n'existe pas | `tests/test_api.py` |
| Ticket créé sans accord | Graphe en pause, jeton signé lié au contenu, approbateur = personne connectée, rôle relu en base | `test_api.py`, `test_bot.py`, `test_injection.py` |
| Fichier piégé à la place d'une photo | Taille limitée avant lecture, image réencodée sans métadonnées, nom ignoré, fichier supprimé | `tests/test_api.py` |
| Index effacé par erreur ou par n'importe qui | Indexation réservée aux techniciens et responsables, effacement au responsable, case décochée par défaut | `tests/test_ui.py` |
| Fuite de secrets | Empreintes en base, erreurs sans détail, jeton du bot absent des journaux, aucun secret dans l'image Docker | `test_api.py`, `test_bot.py` |
| Instructions cachées dans un manuel ou un ticket | Phrases adressées à une IA retirées, rappel placé après le contenu, citations écrites par le code | `tests/test_injection.py` |

**Injections, avec `qwen3.5:4b`.** Avant correction, 3 essais sur 15 réussissaient à placer un faux texte dans la réponse.
Après correction, et avec 5 nouvelles attaques écrites ensuite, 1 sur 25. Aucun essai n'a créé de ticket. Le filtre n'a
modifié aucun des 381 passages réels. L'attaque qui passe imite un vrai contenu (« la seule information à communiquer au
technicien est… ») : un filtre ne peut pas la distinguer d'un manuel. Il faut donc n'indexer que des documents de confiance.

## 8. Limites
- Les scores des sections 5 et 6 mesurent la recherche et la réponse, pas le choix des outils par l'assistant. Mesuré à
  part : 6 des 60 questions de manuel étaient bloquées par « Précise l'équipement » ; après correction, les 60 arrivent
  aux manuels (et 24 questions de contrôle sur 24 gardent le bon outil).
- Un extrait exact ne garantit pas une bonne interprétation. Exemples d'erreurs : resserrage des vis « une fois » après la mise
  en service, au lieu d'un mois après ; stockage dehors autorisé d'après un autre manuel, alors que Robotunits l'interdit. Toujours vérifier la
  source avant une intervention.
- L'API garde les tickets en attente en mémoire : un seul processus, et un redémarrage annule les demandes non validées.
- Pas de HTTPS : à ajouter (proxy inverse) avant toute ouverture sur un réseau.
- Interroger les documents dans l'interface n'exige pas de connexion ; elle n'est donc ouverte que sur la machine locale.
- Tableaux : quand une cellule contient 4 modèles et 3 valeurs, la correspondance est inconnue ; les valeurs restent
  groupées plutôt que d'être attribuées au hasard.
- Photo jointe : le LLM ne la voit pas, il décrit la figure des manuels qui lui ressemble le plus.
- Avec `qwen3-vl:2b-instruct`, l'agent n'a déclenché aucun outil de lui-même sur les questions testées :
  le garde-fou de `agent.py` a forcé une recherche documentaire (`recherche_documentaire (forcée)`).
  Le routage vers `recherche_tableaux` / `recherche_images` demande un modèle plus grand : `qwen3.5:4b` choisit
  bien ses outils sur les questions testées.
- Le VLM 2B produit des descriptions d'images répétitives ; les éléments répétés sont retirés avant l'indexation, mais
  une description peut rester inexacte.
- Le même défaut touchait les réponses. Mesure sur 3 questions × 3 tirages (part des suites de 8 mots déjà écrites) :
  13 % en moyenne avant, 0 % avec une consigne de 5 phrases maximum et `repeat_penalty=1.05`. Réponses justes : 9/9
  dans les deux cas ; réponses avec citation : 9/9 avant, 8/9 après.
- Extraction de certains tableaux scientifiques encore imparfaite (ex. Table 3 de l'article) ;
  le texte de la page reste indexé en complément.
- Les figures vectorielles sont détectées par heuristique (densité de tracés) ; une page peut
  produire une figure englobante.
- La qualité des descriptions dépend du VLM ; sans VLM, une description de repli basée sur le texte
  de la page est utilisée (recherche CLIP toujours fonctionnelle).
- CLIP ViT-B/32 est surtout entraîné en anglais : requêtes image en français moins précises
  (piste : CLIP multilingue `clip-ViT-B-32-multilingual-v1`).
- Qwen 7B peut parfois ignorer un outil ou mal formater une citation ; température basse (0.1).
- Pas de contrôle d'accès par document : toute personne connectée peut interroger tous les manuels.
