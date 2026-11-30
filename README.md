# Memento

Assistant de mémoire local, sans écran ni bouton, pour une personne atteinte de la maladie d'Alzheimer. Il reconnaît les proches enrôlés avec leur consentement, note qui est passé et où sont les objets, et répond à voix haute à partir du graphe de souvenirs de la personne. Quand la mémoire ne contient pas le fait, il dit qu'il ne sait pas. Pour les aidants, les familles et les équipes qui construisent des aides cognitives.

![Démo : proches reconnus, inconnu laissé sans nom, puis questions parlées et réponses tirées des événements](showcase/demo.gif)

*Relecture d'un scénario de synthèse enregistré par `showcase/make_showcase.sh` ([`showcase/demo.mp4`](showcase/demo.mp4)). Visages de synthèse (SFHQ, CC0), famille fictive.*

```bash
docker compose up -d ollama && docker compose exec ollama ollama pull qwen2.5:1.5b
uv sync --extra vision --extra bridge --extra voice-fast
uv run memento init --demo && uv run memento run --device replay --video demo --no-voice   # rejoue la matinée de démonstration
uv run memento ask "Qui ai-je vu ce matin ?"
```

## Résultats

Machine : Intel Xeon 8 vCPU, 31 Go, sans GPU. Même LLM local (`qwen2.5:1.5b` via Ollama) pour tous les systèmes. Réglages faits sur la partie dev uniquement ; les chiffres ci-dessous viennent de la partie tenue à l'écart. Intervalles à 95 % par bootstrap.

### Questions sur la mémoire

280 questions en français sur 14 patients fictifs (140 dev, 140 tenues à l'écart) : proches, routines, médicaments, rendez-vous, souvenirs, événements produits par la chaîne de reconnaissance, et 28 questions par partie dont la réponse est absente de la mémoire. Une réponse non fondée est une réponse affirmée et fausse.

| Système | Réponses justes | Réponses non fondées | Abstention quand le fait manque |
|---|---|---|---|
| **Memento** | **89,3 %** [83,6 ; 94,3] | **3,6 %** [0,7 ; 7,1] | 82,1 % |
| RAG vectoriel | 67,1 % [59,3 ; 75,0] | 19,3 % [12,9 ; 26,4] | 57,1 % |
| Contexte complet | 68,6 % [60,7 ; 75,7] | 21,4 % [15,0 ; 28,6] | 32,1 % |
| Mem0 (mode brut) | 65,7 % [57,9 ; 73,6] | 21,4 % [15,0 ; 28,6] | 57,1 % |
| Memento v1 (tour 1) | 46,4 % | 7,9 % | 85,7 % |

Memento dépasse chaque référence sur les deux mesures principales ; l'écart avec Mem0 est de +23,6 points de réponses justes [13,6 ; 32,1] et de -17,9 points de réponses non fondées [-25,0 ; -10,7]. Memento v1 s'abstient plus souvent quand le fait manque (85,7 % contre 82,1 %), au prix de 57 % d'abstentions à tort contre 9 %.

```bash
uv run python bench/memory_qa/run.py answer --system memento --split heldout   # idem vector_rag, full_context, mem0, memento_v1
uv run python bench/memory_qa/run.py report --split heldout --out bench/results/memory_qa_heldout.json
```

Non mesurés : LongMemEval, LoCoMo, Graphiti/Zep et Letta. Mem0 tourne en mode brut (`infer=False`) car son extraction ne renvoie aucun souvenir avec ce LLM (`MEM0_INFER=1` pour la relancer).

### Visages, identification en ensemble ouvert

LFW (version funneled, usage recherche, téléchargé à l'exécution, jamais versionné). 109 identités tenues à l'écart, 200 tirages de 8 personnes enrôlées avec 4 photos chacune, 1 200 inconnus. Seuil fixé sur dev. Les dégradations (flou de mouvement, faible lumière, distance, occultation) sont simulées sur les images ; les vues de côté sont un sous-ensemble de LFW.

| Chaîne | Rang 1 | TAR à FAR 1e-3 | Inconnu nommé comme proche, au TAR de Memento |
|---|---|---|---|
| **Memento** (YuNet + SFace, gabarits multiples) | 99,9 % | 99,7 % | **0,15 %** [0,10 ; 0,80] |
| SFace simple | 99,9 % | 99,5 % | 0,48 % [0,27 ; 2,04] |
| facenet-pytorch | 99,8 % | 94,0 % | 51,5 % |
| dlib | 99,6 % | 87,4 % | n'atteint pas ce TAR |
| InsightFace buffalo_l (référence non commerciale) | 99,9 % | 99,9 % | 0,02 % [0,01 ; 0,11] |

TAR à FAR 1e-3 sous dégradation :

| Chaîne | Flou | Faible lumière | Distance | Occultation | Vue de côté |
|---|---|---|---|---|---|
| Memento | 92,9 % | 76,9 % | 94,5 % | 95,5 % | 99,5 % |
| SFace simple | 90,3 % | 73,9 % | 91,5 % | 94,0 % | 99,4 % |
| facenet-pytorch | 46,3 % | 48,9 % | 46,7 % | 56,8 % | 93,1 % |
| dlib | 39,9 % | 34,5 % | 37,7 % | 25,4 % | 77,8 % |
| InsightFace buffalo_l | 98,8 % | 99,6 % | 99,4 % | 99,4 % | 99,5 % |

InsightFace gagne sur toutes les mesures de visage, nettement en faible lumière. Ses poids sont réservés à la recherche non commerciale : ils servent ici de référence, sont téléchargés à l'exécution et ne sont ni livrés ni versionnés. Parmi les chaînes à licence permissive, Memento a le plus faible taux d'inconnus nommés à TAR égal dans chaque condition.

```bash
uv run python bench/face_bench.py embed --pipeline memento   # idem sface_plain, facenet, dlib, insightface
uv run python bench/face_bench.py report --out bench/results/face_openset.json
```

### Latence sur CPU

| Mesure (médiane) | Valeur | Cible |
|---|---|---|
| Aller-retour vocal, voix Kokoro | 1,72 s [1,54 ; 1,92] | moins de 3 s : atteinte |
| Premier son, voix Kokoro | 1,72 s | moins de 1,5 s : manquée |
| Aller-retour vocal, voix Piper | 1,24 s [0,98 ; 1,52] | atteinte |
| Premier son, voix Piper | 1,24 s | atteinte |
| Transcription (faster-whisper small int8) | 0,32 s | |
| Réponse (recherche + LLM + garde-fous) | 0,83 s | |
| Chaîne de reconnaissance, par image | 17 ms (90e centile 59 ms) | moins de 150 ms : atteinte |

Au tour 1 l'aller-retour prenait 15,4 s, dont 10,9 s pour Qwen3-TTS. Les réponses tiennent en une phrase, donc le premier son coïncide avec la fin de l'aller-retour. Qualité de voix estimée par UTMOS22 : Kokoro 3,50, Piper 3,71. Piper est une option : son moteur est sous GPL-3.0 et Memento ne l'installe pas par défaut. Les questions du banc sont synthétisées ; Whisper small entend parfois « est-je » pour « ai-je ».

```bash
uv run python bench/latency.py voice --out bench/results/latency_voice.json
uv run python bench/latency.py face --out bench/results/latency_face.json
```

### Changements mesurés

| Changement | Effet mesuré | Décision |
|---|---|---|
| Réponse directe aux questions « Qui est X ? » | dev : +0,7 point de réponses justes, -0,7 point de réponses non fondées | gardé |
| Décodage Whisper sur fenêtre courte au lieu de 30 s | transcription 1,78 s à 0,32 s ; 34 transcriptions exactes sur 48 contre 35 | gardé |
| Marge de décision visage 0,0 au lieu de 0,05 | dev : TAR 93,16 % contre 93,17 %, inconnus nommés 0,1223 % contre 0,1225 % | annulé |
| Whisper base au lieu de small | 0,49 s, mais 6 questions sur 12 mal transcrites contre 3 | annulé |
| Kokoro en float32 au lieu d'int8 | 0,67 s par phrase contre 0,57 s | annulé |
| Extraction de faits par Mem0 (`infer=True`) | 0 souvenir extrait sur 40 documents | mode brut retenu |

![Résultats tenus à l'écart et latences](showcase/poster.png)

## Comment ça marche

```mermaid
flowchart LR
    Cam[Caméra 2 images/s] --> V[YuNet + SFace<br/>lieux, objets]
    V --> E[(Événements datés)]
    E --> G[(Graphe de souvenirs<br/>Neo4j + ChromaDB)]
    Q[Question parlée] --> W[faster-whisper]
    W --> R[Faits retenus]
    G --> R
    R --> L[LLM local<br/>Ollama]
    L --> C{Garde-fous<br/>ancrage, abstention}
    C --> T[Kokoro ou Piper]
    T --> A[Réponse parlée]
    V -. proche stable .-> T
```

- **Reconnaissance** (`memento.vision`) : détection YuNet (MIT), gabarits SFace (Apache-2.0), lieux et objets par MobileNetV2 (Apache-2.0). Une personne non enrôlée reste « personne inconnue » : ni nom, ni gabarit, ni chuchotement. Un proche resté stable 4 images est annoncé une fois (« C'est Hugo, ton petit-fils »), puis plus pendant 10 minutes.
- **Mémoire** : personnes, lieux et objets reconnus deviennent des événements datés, fusionnés avec le graphe rempli par les aidants. `Memento.sync_graph(engine)` les écrit dans Neo4j et ChromaDB.
- **Réponse** (`memento.conversation.grounded`) : les questions sur les événements (« Qui ai-je vu ce matin ? ») reçoivent une réponse sans LLM. Les autres passent par le LLM, puis par des garde-fous qui bloquent tout nom, heure, date ou lieu absent des faits retenus et renvoient « Je ne sais pas, je n'ai pas cette information en mémoire. »
- **Appareils** (`memento.device`) : webcam et micro, relecture de fichiers, pont WebSocket pour une application compagnon ou un adaptateur de lunettes. Aucun SDK de lunettes n'est choisi ; voir [`docs/glasses.md`](docs/glasses.md).
- **Vie privée** : enrôlement sur consentement, gabarits chiffrés (AES-GCM), aucune image conservée par défaut, journal local, effacement d'une personne. Voir [`docs/privacy.md`](docs/privacy.md).

### Commandes

| Commande | Effet |
|---|---|
| `memento init [--demo \| --snapshot fichier.json]` | crée le dossier de données local |
| `memento enrol person --id ... --name ... --consent-by ... photos` | enrôle un proche consentant à partir de 3 à 5 photos ; aussi `place` et `object` |
| `memento run --device webcam\|replay\|bridge` | lance l'assistant sur un appareil |
| `memento ask "..."` | pose une question en texte |
| `memento delete-person ID` | efface gabarits, journal et fiche de la personne |
| `memento log` | affiche le journal local des reconnaissances |
| `memento demo-photos DOSSIER` | écrit les portraits de synthèse pour le tutoriel |

API Python :

```python
from datetime import datetime
from memento.app import Memento

memento = Memento.open("~/.memento")
result = memento.see(frame, timestamp)          # visages, lieu, objets, chuchotements, événements
answer = memento.ask("Où sont mes clés ?", now=datetime.now())
print(answer.text, answer.abstained)
```

Tutoriel sur une famille fictive : [`docs/tutorial.md`](docs/tutorial.md). `docker compose up -d` lance Neo4j, ChromaDB et Ollama. Tests : `uv run pytest` (143 tests, plus un test de pile réelle avec `MEMENTO_STACK_TESTS=1`).

## Détails

Memento est une prothèse cognitive vocale destinée aux patients atteints de la maladie d'Alzheimer. L'idée centrale est simple : donner au patient un accès permanent, à portée de voix, à sa propre mémoire personnelle. Un compagnon vocal qui connaît ses proches, ses habitudes, ses souvenirs et ses routines, et peut y répondre à tout moment de manière naturelle et rassurante, sans écran, sans bouton, sans aucune interaction cognitive requise.

La mémoire du patient est alimentée de deux façons : par les aidants et la famille via une application dédiée, et de manière automatique en captant le contexte des interactions quotidiennes (visites, conversations, émotions) avec le consentement de chacun. Ce contexte vivant est stocké dans un graphe de mémoire personnalisé et affectif, bien au-delà de ce que peut offrir n'importe quel assistant généraliste.

Le projet vise à réduire les moments de confusion et d'angoisse, à préserver l'autonomie le plus longtemps possible, et à soulager les aidants. La couche visuelle reconnaît les proches enrôlés avec leur consentement, les pièces et quelques objets, et écrit ces observations dans la mémoire. Elle tourne aujourd'hui sur webcam, sur relecture de fichiers et derrière un pont WebSocket ; l'intégration à des lunettes connectées reste à faire (voir `docs/glasses.md`).

### Architecture du pipeline

```
Microphone
    ↓
Whisper + VAD  (Speech-to-Text local)
    ↓
LlamaIndex  (orchestration RAG)
    ↓
ChromaDB ←→ Neo4j  (index sémantique ↔ graphe de mémoire)
    ↓
LLM local compatible OpenAI (Ministral 3 8B visé ; qwen2.5:0.5b pour la démo CPU)
    ↓
Qwen3-TTS  (Text-to-Speech voix clonée)
    ↓
Haut-parleur
```

### Fonctionnement de la memoire

La memoire suit une logique knowledge graph + recherche semantique.

1. Ingestion:
- l'application compose un `PatientMemorySnapshot`
- le snapshot est d'abord normalise/reconcilie (`reconcile_snapshot`) pour traiter doublons et conflits de saisie
- le snapshot est synchronise via `MemorySyncEngine.sync_snapshot(...)`
- le moteur met a jour en parallele, dans une transaction explicite graph/index:
    - le graphe patient (relations explicites)
    - l'index semantique (recuperation contextuelle)
- chaque transaction peut etre journalisee (WAL JSONL) et rejouee au redemarrage (`auto_recover=True`)

2. Recuperation:
- `MemorySyncEngine.recall(...)` retrouve des souvenirs pertinents
- l'hydratation graphe est calculee en passe unique pour limiter la latence quand `top_k` augmente
- avec `Neo4jGraphStore`, les contextes des candidats sont recuperes en batch (`batch_recall_context`)
- les souvenirs archives sont filtres par defaut (option `include_archived=True` pour les reinclure)
- une couche emotionnelle ajuste dynamiquement les poids cliniques (agitation, tristesse, calme)
- les hits sont reclasses avec un score clinique explicable (`score_breakdown`)
- `MemorySyncEngine.reorientation_context(...)` produit un contexte de reassurance pret a etre injecte dans la reponse vocale

Voir la documentation detaillee de la couche memory:
- `src/memento/memory/README.md`

### Chemin de la donnee

Chemin ecriture:

`PatientMemorySnapshot`
-> reconciliation d'entree
-> projection graphe
-> ecriture `GraphStore`
-> projection documents
-> ecriture `SemanticIndex`

Chemin lecture:

`question patient`
-> recherche semantique
-> enrichment graphe en passe unique
-> scoring explicable
-> contexte de reorientation
-> generation de reponse vocale

### Orchestration conversationnelle

La couche conversationnelle relie la memoire au modele de generation.

Boucle executee:

`question patient`
-> `MemorySyncEngine.reorientation_context(...)`
-> injection du contexte patient dans le prompt
-> generation du texte assistant
-> trace des souvenirs utilises

Le contexte injecte contient notamment:

- l'identite du patient
- les reperes rassurants (`anchors`)
- les notes de soin (`care_notes`)
- les proches de confiance
- les routines immediates
- les souvenirs recuperes et leurs signaux de ranking

L'orchestrateur actuel utilise `ConversationOrchestrator.respond(...)` pour:

- recuperer le `PatientReorientationContext`
- construire un prompt utilisateur avec ce contexte memoire
- appeler un backend de generation
- retourner la reponse, le contexte et la trace de retrieval

Exemple minimal:

```python
from memento import (
    ConversationGeneration,
    ConversationMessage,
    ConversationOrchestrator,
    MemorySyncEngine,
)


class FakeConversationBackend:
    def generate(self, messages, *, model_name, temperature):
        return ConversationGeneration(
            text="Claire vient dimanche pour le dejeuner.",
            model_name=model_name,
        )


engine = MemorySyncEngine()
engine.sync_snapshot(snapshot)

orchestrator = ConversationOrchestrator(
    memory_engine=engine,
    backend=FakeConversationBackend(),
)

response = orchestrator.respond(
    "rose",
    "Qui vient dimanche ?",
)

print(response.answer)
print(response.context.patient_display_name)
print(response.trace.retrieved_memories)
```

### Runtime bout-en-bout

Le depot contient maintenant un runtime live qui chaine:

`micro -> VAD streaming -> Whisper -> memory -> LLM -> Qwen TTS -> speaker`

Pieces ajoutees:

- backend LLM HTTP compatible OpenAI:
  - `OpenAICompatibleConversationBackend`
- runtime live:
  - `MementoRuntime`
- bootstrap depuis un snapshot JSON:
  - `python -m memento.runtime`

Le backend conversationnel vise un endpoint compatible `/v1/chat/completions`
(par exemple un serveur local expose en mode OpenAI-compatible).

Exemple minimal de snapshot JSON:

```json
{
  "patient": {
    "patient_id": "rose",
    "display_name": "Rose Martin",
    "preferred_name": "Mamie Rose",
    "care_notes": ["Rassurer avant de recontextualiser."],
    "anchors": ["Appartement rue des Lilas"]
  },
  "people": [
    {
      "person_id": "claire",
      "name": "Claire Martin",
      "relationship_to_patient": "sa fille",
      "notes": "Vient le dimanche.",
      "emotional_significance": 0.95
    }
  ],
  "places": [],
  "routines": [],
  "episodes": []
}
```

Lancement du runtime:

```bash
uv run python -m memento.runtime \
  --snapshot-file ./patient_snapshot.json \
  --llm-base-url http://127.0.0.1:11434/v1 \
  --llm-model "Ministral 3 8B"
```

Options utiles:

- `--microphone-device`
- `--speaker-device`
- `--whisper-device cpu|cuda`
- `--tts-speaker`
- `--disable-interrupt-on-speech`
- `--max-frames` pour un smoke test court

### Front runtime React

Le runtime dispose maintenant d'un front React avec une grande sphere centrale, une capture micro navigateur, un fallback texte, et une integration HTTP vers le pipeline Python.

Lancer l'API runtime :

```bash
uv run python -m memento.runtime.web \
  --snapshot-file ./patient_snapshot.json \
  --host 127.0.0.1 \
  --port 8000
```

Lancer le front React :

```bash
cd frontend/runtime-react
npm install
npm run dev
```

Le front permet de regler :

- l'URL de l'API runtime
- le snapshot patient JSON
- l'endpoint LLM compatible OpenAI
- le modele Whisper
- la configuration Qwen TTS

### Comment tester

#### Installer l'environnement

```bash
uv sync --all-extras
```

#### Lancer les tests unitaires

```bash
uv run python -m pytest
```

#### Tester la transcription micro avec Streamlit

```bash
uv run streamlit run experimentations/streamlit_whisper_app.py
```

Ensuite :
- autoriser l'acces au microphone dans le navigateur
- enregistrer une phrase avec le bouton de capture
- cliquer sur `Transcribe`
- lire la transcription mot par mot puis la transcription complete

Notes :
- le depot est maintenant configure par defaut pour `Whisper large-v3`
- au premier lancement, `openai-whisper` peut telecharger le modele choisi
- `large-v3` sur `cpu` fonctionne, mais le chargement initial et l'inference peuvent etre lents
- la capture micro temps reel utilise `sounddevice`
- `ffmpeg` reste necessaire pour les transcriptions depuis un fichier audio, mais le flux micro capture en memoire n'en depend pas
- le mode `cuda` avec `fp16` est recommande si une GPU compatible est disponible
- les modeles `tiny`, `base` ou `small` restent utiles pour des essais rapides
- le projet pinne maintenant `torch` sur l'index PyTorch `cu128` pour eviter qu'un `uv sync` reinstalle un build CPU-only

#### Tester le TTS avec Streamlit

Installer d'abord le runtime local recommande pour `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` :

```bash
uv pip install -U qwen-tts
```

Ensuite lancer le labo TTS :

```bash
uv run streamlit run experimentations/streamlit_tts_app.py
```

Notes :
- la doc officielle Qwen recommande le package Python `qwen-tts`
- le modele `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` se charge localement via `Qwen3TTSModel.from_pretrained(...)`
- `Synthese seulement` genere un preview audio dans le navigateur
- `Synthese + server speaker` joue sur les haut-parleurs de la machine qui execute Streamlit
- le front expose `speaker`, `langue` et `instruction` pour le mode `CustomVoice`
- le chemin `wav` reste le plus simple pour les essais locaux

#### Utiliser la restitution vocale

Verifier d'abord que `qwen-tts` et ses dependances runtime sont installes.

Exemple minimal :

```python
from memento import (
    DEFAULT_QWEN_TTS_LANGUAGE,
    DEFAULT_QWEN_TTS_MODEL_NAME,
    DEFAULT_QWEN_TTS_SPEAKER,
    QwenTTSBackend,
    SoundDeviceOutput,
    SpeakerPlayer,
    SpeechSynthesizer,
    TextToSpeechConfig,
    VoiceResponsePipeline,
)

tts_config = TextToSpeechConfig(
    model_name=DEFAULT_QWEN_TTS_MODEL_NAME,
    voice_id=DEFAULT_QWEN_TTS_SPEAKER,
    language=DEFAULT_QWEN_TTS_LANGUAGE,
    response_format="wav",
    instruction="Parle calmement et rassure la personne.",
)

pipeline = VoiceResponsePipeline(
    synthesizer=SpeechSynthesizer(
        backend=QwenTTSBackend(config=tts_config),
        config=tts_config,
    ),
    player=SpeakerPlayer(device=SoundDeviceOutput()),
)

result = pipeline.speak("Bonjour Charles, je suis la pour t'aider.")
print(result.metrics.end_to_end_latency_ms, result.meets_targets)
```

## Limites connues

- Avec la voix par défaut (Kokoro), le premier son arrive après 1,72 s en médiane, au-dessus de la cible de 1,5 s. L'étape de réponse du LLM pèse le plus.
- InsightFace, référence non commerciale, nomme moins d'inconnus que Memento à TAR égal. En faible lumière le TAR de Memento tombe à 77 %.
- Les conditions de lunettes sont simulées sur des photos LFW ; rien n'a été enregistré sur de vraies lunettes et aucun SDK n'est intégré.
- Le jeu de questions est fictif et généré ; LongMemEval, LoCoMo, Graphiti/Zep et Letta n'ont pas été mesurés.
- `memento run` utilise le graphe local ; l'ancien runtime micro (`python -m memento.runtime`) et le front React ne passent pas encore par la réponse ancrée.
- `snapshot.json`, `scene.npz` et `events.sqlite` ne sont pas chiffrés ; seul le fichier des gabarits de visages l'est.
- Aucune évaluation clinique, aucune donnée de patient réel. Une analyse d'impact (AIPD) est nécessaire avant tout usage réel.
