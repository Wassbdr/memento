# Tutoriel : votre propre graphe familial (fictif)

Ce tutoriel construit une famille fictive, enrôle deux proches, rejoue une matinée filmée et pose des questions. Il n'utilise que des personnes inventées et des portraits de synthèse. Durée : 10 minutes sur un portable sans GPU.

## 1. Installer

```bash
uv sync --extra vision --extra bridge --extra voice-fast
docker compose up -d ollama && docker compose exec ollama ollama pull qwen2.5:1.5b
export MEMENTO_HOME=~/memento-tuto
```

Neo4j et ChromaDB ne sont pas nécessaires pour ce tutoriel : la commande `memento` lit le graphe depuis `snapshot.json`. La section 7 montre comment l'écrire dans les deux bases.

## 2. Décrire la famille

Le graphe est un fichier JSON : la personne aidée, ses proches, ses lieux, ses routines et ses souvenirs datés. [`docs/examples/famille.json`](examples/famille.json) décrit Jeanne Morel, sa fille Hélène, son petit-fils Lucas et son aide à domicile Nadia. Copiez ce fichier et changez les noms.

```bash
uv run memento init --snapshot docs/examples/famille.json
# ~/memento-tuto : 3 personnes dans le graphe
```

## 3. Enrôler les proches consentants

Chaque personne fournit 3 à 5 photos et son accord. `--consent-by` est obligatoire : il enregistre qui a consenti. Pour ce tutoriel, `demo-photos` écrit des portraits de synthèse dans un dossier.

```bash
uv run memento demo-photos /tmp/photos
uv run memento enrol person --id grandson --name "Lucas Morel" --relationship "son petit-fils" \
    --consent-by "Hélène Morel, mère de Lucas" /tmp/photos/grandson_*.jpg
uv run memento enrol person --id daughter --name "Hélène Morel" --relationship "sa fille" \
    --consent-by "Hélène Morel" /tmp/photos/daughter_*.jpg
uv run memento people
```

Les photos ne sont pas copiées. Seuls des gabarits chiffrés sont écrits dans `faces.bin`.

## 4. Enrôler une pièce et un objet

```bash
uv run memento enrol place  --id kitchen --name "la cuisine" /tmp/photos/kitchen_*.jpg
uv run memento enrol object --id keys    --name "vos clés"   /tmp/photos/keys_*.jpg
```

## 5. Rejouer une matinée

L'appareil `replay` lit une vidéo, un dossier d'images ou la séquence de démonstration (28 images à 2 images par seconde : Lucas entre dans la cuisine, les clés sont sur la table, Hélène arrive, puis un inconnu).

```bash
uv run memento run --device replay --video demo --no-voice
# [say] C'est Lucas, ton petit-fils.
# [say] C'est Hélène, ta fille.
uv run memento log
```

L'inconnu ne déclenche aucun chuchotement et n'apparaît pas dans le journal. Avec une webcam : `uv run memento run --device webcam`.

## 6. Poser des questions

```bash
uv run memento ask "Qui ai-je vu aujourd'hui ?"
# Aujourd'hui, vous avez vu Lucas Morel, votre petit-fils et Hélène Morel, votre fille.
uv run memento ask "Où sont mes clés ?"
# Vos clés sont dans la cuisine.
uv run memento ask "Qui est Lucas ?"
# Lucas Morel est votre petit-fils. Lucas vient le mercredi après l'école et joue aux dominos.
uv run memento ask "Quel médicament est-ce que je prends le matin ?"
# Vous prenez Donépézil le matin.
uv run memento ask "Qui est mon médecin ?"
# Je ne sais pas, je n'ai pas cette information en mémoire.
```

La dernière réponse est voulue : aucun médecin n'est dans le graphe, donc Memento ne devine pas. Les réponses rédigées par le LLM peuvent varier d'un mot à l'autre ; les réponses sur les personnes vues sont construites sans LLM. `--speak reponse.wav` écrit la réponse parlée.

## 7. La même chose en Python

```python
from datetime import datetime
import cv2
from memento.app import Memento, ollama_generate

memento = Memento.open("~/memento-tuto", generate=ollama_generate("qwen2.5:1.5b"))
result = memento.see(cv2.imread("/tmp/photos/grandson_1.jpg"), datetime.now().timestamp())
print(memento.ask("Qui est-ce ?").text)
print(memento.ask("Où sont mes clés ?").text)
memento.close()
```

Pour écrire le graphe et les événements observés dans Neo4j et ChromaDB (`docker compose up -d`), passez un `MemorySyncEngine` à `memento.sync_graph(engine)` ; `memento.demo.stack` montre comment le construire.

## 8. Effacer une personne

```bash
uv run memento delete-person grandson
```

Les gabarits, les lignes du journal et la fiche du graphe de Lucas sont supprimés. Voir [`privacy.md`](privacy.md).
