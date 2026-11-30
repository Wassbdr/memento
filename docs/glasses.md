# Lunettes connectées : brancher un appareil sur Memento

Memento ne dépend d'aucun SDK de lunettes. Tout appareil passe par la couche `memento.device`. Aucun SDK n'est choisi à ce stade ; ce document décrit le contrat, les budgets et ce que chaque SDK actuel expose.

## Le contrat `memento.device`

| Interface | Rôle | Obligatoire |
|---|---|---|
| `FrameSource` | itère des `Frame` (image BGR, horodatage, numéro) | oui pour la reconnaissance |
| `AudioSource` | itère des `AudioChunk` (float32 mono, 16 kHz) | oui pour les questions |
| `AudioSink` | joue des échantillons mono | oui |
| `Display` | affiche une ligne de texte | non |
| `Haptics` | vibration courte | non |

Trois implémentations sont fournies :

- `webcam` : caméra et micro du portable (`memento run --device webcam`) ;
- `replay` : fichier vidéo ou dossier d'images, WAV optionnel, horloge déterministe (`memento run --device replay --video demo`). C'est l'appareil des tests et des bancs d'essai ;
- `bridge` : serveur WebSocket (`memento run --device bridge --port 8765 --token ...`). Une application compagnon sur téléphone ou un adaptateur de SDK ne fait que transmettre caméra et micro.

## Protocole du pont (version 1)

Une connexion WebSocket par appareil, chemin `/v1/device`.

Messages texte : objets JSON avec un champ `type`.

| Sens | `type` | Champs |
|---|---|---|
| appareil vers serveur | `hello` | `protocol` (1), `device`, `capabilities`, `token` si exigé |
| serveur vers appareil | `welcome` | `protocol`, `frame` {`fps`, `max_width`, `jpeg_quality`}, `audio` {`sample_rate`, `format` `pcm_s16le`, `channels` 1} |
| serveur vers appareil | `set_frame_rate` | `fps` |
| serveur vers appareil | `speak_begin`, `speak_end` | `id`, `sample_rate` |
| serveur vers appareil | `display` | `text`, `seconds` |
| serveur vers appareil | `haptic` | `pattern` |
| serveur vers appareil | `error` | `reason` |
| appareil vers serveur | `event` | libre (bouton, lunettes retirées, batterie) |
| appareil vers serveur | `bye` | aucun |

Messages binaires : en-tête de 16 octets, puis la charge utile.

| Octets | Contenu |
|---|---|
| 0 | type : 1 = image JPEG, 2 = micro PCM16LE mono, 3 = haut-parleur PCM16LE mono |
| 1 | drapeaux (0) |
| 2-3 | réservé (0) |
| 4-7 | numéro de séquence, entier non signé 32 bits gros-boutiste |
| 8-15 | heure de capture, float64 gros-boutiste, secondes Unix |

Le serveur ne garde que l'image la plus récente : un consommateur lent ne crée pas de file d'attente. Le jeton est comparé en temps constant. Le pont ne chiffre pas le transport : hors réseau domestique de confiance, le placer derrière TLS (`wss://`).

### Écrire un adaptateur

Un adaptateur tient en quatre étapes : ouvrir le WebSocket et envoyer `hello` ; appliquer `welcome` (cadence, largeur maximale, qualité JPEG, fréquence audio) ; pousser les images JPEG et le micro en PCM16 ; jouer les messages binaires de type 3 entre `speak_begin` et `speak_end`. `memento.device.bridge` contient un client de référence en Python, utilisé par `tests/test_device.py`.

## Fonctionnement événementiel et budgets

La caméra tourne à 2 images par seconde au repos. Le serveur peut changer la cadence avec `set_frame_rate` (par exemple 0,5 image par seconde quand personne n'est en vue). La parole n'est transmise qu'après détection de voix ; la reconnaissance de lieux et d'objets ne tourne qu'une image sur quatre.

Débit montant, calculé à partir des réglages par défaut du pont :

| Flux | Hypothèse | Débit |
|---|---|---|
| Images | JPEG 640 px de large, qualité 70, 40 ko par image (hypothèse pour une scène réelle ; 17 ko mesurés sur les images synthétiques de la démo), 2 images/s | environ 640 kbit/s |
| Images au repos | même image, 0,5 image/s | environ 160 kbit/s |
| Micro | PCM16 mono 16 kHz, pendant la parole seulement | 256 kbit/s |
| Haut-parleur | PCM16 mono 24 kHz (Kokoro), pendant la réponse | 384 kbit/s |

Ces débits dépassent ce que le Bluetooth LE transporte de façon fiable : le flux d'images demande du Wi-Fi ou un relais par le téléphone. Un codec audio (Opus, LC3) diviserait le débit audio par dix environ ; il n'est pas dans la version 1 du protocole.

Batterie : aucune mesure sur lunettes n'a été faite, faute de matériel. Les leviers sont connus (cadence basse, capture déclenchée par un événement, radio en veille entre deux images), leur effet reste à mesurer sur chaque appareil.

## Budget de latence par étape

Mesures sur CPU (commande `python bench/latency.py`, machine et valeurs dans le README). Le transport n'est pas mesuré : il dépend de l'appareil.

| Étape | Où | Budget visé |
|---|---|---|
| Capture et encodage JPEG | lunettes | 50 ms |
| Transport de l'image | lunettes vers téléphone vers serveur | 100 ms |
| Détection et reconnaissance du visage | serveur | 150 ms par image |
| Fin de parole (silence) | serveur | 450 ms |
| Transcription | serveur | 700 ms |
| Recherche des faits et réponse | serveur | 800 ms |
| Première phrase synthétisée | serveur | 500 ms |
| Transport et lecture audio | serveur vers lunettes | 150 ms |

## Répartition lunettes, téléphone, serveur domestique

| Élément | Lunettes | Téléphone | Serveur domestique |
|---|---|---|---|
| Caméra, micro, haut-parleur | oui | | |
| Adaptateur du SDK, client du pont | | oui | |
| Détection de voix | possible | possible | oui (actuel) |
| Visages, lieux, objets | | possible (modèles ONNX de 39 Mo et 14 Mo) | oui (actuel) |
| Transcription, LLM, synthèse | | | oui |
| Graphe de souvenirs, galerie chiffrée, journal | | | oui |

Les gabarits biométriques et le graphe ne quittent pas le serveur domestique.

## SDK de lunettes : ce que chacun expose

Relevé factuel d'après la documentation publique des fabricants, consultée le 30 novembre 2026. Les SDK évoluent vite : vérifier la source avant toute décision.

| Plateforme | Caméra | Micro | Sortie audio | Écran | Où tourne le code | Source |
|---|---|---|---|---|---|---|
| Meta Wearables Device Access Toolkit (lunettes Ray-Ban Meta et apparentées) | vidéo ou photos envoyées à l'application mobile, sur autorisation de l'utilisateur | oui, par le profil Bluetooth mains libres | oui, haut-parleurs des lunettes | selon le modèle | application iOS ou Android (Swift, Kotlin) ; une seule session à la fois | [wearables.developer.meta.com](https://wearables.developer.meta.com/docs/build-overview/) |
| Brilliant Labs Frame | oui, pilotée par l'application hôte en Bluetooth | oui | non documentée dans la page consultée | oui | application hôte (Python, Flutter) ; scripts Lua sur les lunettes | [docs.brilliant.xyz](https://docs.brilliant.xyz/frame/frame-sdk/) |
| Mentra Live (Mentra Bluetooth SDK) | capture photo, diffusion RTMP, SRT ou WebRTC vers un point d'entrée choisi | oui | oui | non mentionné dans la page consultée | application Android, iOS, macOS ou React Native | [docs.mentraglass.com](https://docs.mentraglass.com/bluetooth-sdk/overview) |
| MentraOS | commandes caméra selon les lunettes | oui | selon les lunettes | selon les lunettes | mini-applications TypeScript, exécutées sur le téléphone | [mentraglass.com/os](https://mentraglass.com/os) |
| Even Realities G1 (protocole BLE de démonstration) | pas de caméra exposée | flux audio LC3, 30 s au plus par prise | non documentée | texte et images 1 bit 576 x 136 | application mobile, deux liaisons BLE (une par branche) | [EvenDemoApp](https://github.com/even-realities/EvenDemoApp) |
| Snap Spectacles (Lens Studio, CameraModule) | flux d'images jusqu'à 30 images/s, photos haute résolution | non relevé dans la page consultée | non relevé | oui | Lens sur les lunettes ; envoyer des images à un serveur exige une autorisation dédiée pour publier | [developers.snap.com](https://developers.snap.com/spectacles/about-spectacles-features/apis/camera-module) |

Android XR (Jetpack XR SDK) est en préversion pour développeurs ; ses interfaces pour lunettes n'ont pas été relevées ici.

Ce que cela implique pour Memento, sans choisir : les plateformes qui remettent caméra et micro à une application mobile (Meta, Mentra, Frame) se branchent par un adaptateur côté téléphone qui parle le protocole du pont. Les lunettes sans caméra exposée ne couvrent que la partie vocale. Les plateformes où le code tourne sur les lunettes demandent un client du pont écrit dans leur langage.
