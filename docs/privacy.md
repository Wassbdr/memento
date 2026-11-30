# Vie privée et sécurité

Memento traite des données biométriques (gabarits de visage) et des données de santé (maladie d'Alzheimer, traitements). Les deux relèvent de l'article 9 du RGPD. Ce document décrit ce que le code fait, ce qu'il ne fait pas et ce qui reste à la charge de la personne ou de l'établissement qui déploie Memento. Il ne remplace pas un avis juridique.

## Ce que le code garantit

| Règle | Mise en œuvre | Vérifié par |
|---|---|---|
| Enrôlement sur consentement uniquement | `memento enrol person` refuse sans `--consent-by` ; le nom de la personne qui a consenti et la date sont stockés avec le gabarit | `tests/test_app.py::test_enrolment_needs_consent`, `tests/test_vision.py` |
| Aucune identification des personnes non enrôlées | Un visage sous le seuil ou sous la marge reste `unknown person`. Aucun gabarit, aucun nom et aucune image d'inconnu ne sont conservés ; le journal ne contient pas d'entrée pour eux (l'option `log_unknown` de l'API, désactivée par défaut, ajoute une ligne anonyme « personne inconnue » sans vecteur) | `tests/test_app.py::test_who_is_this_never_names_a_stranger` |
| Aucune image stockée par défaut | `Memento.see()` lit l'image en mémoire, en tire des vecteurs, puis l'abandonne. Le dossier de données ne contient que `snapshot.json`, `faces.bin`, `faces.key`, `scene.npz`, `events.sqlite` | `tests/test_app.py::test_nothing_but_embeddings_is_stored_and_the_gallery_is_encrypted` |
| Gabarits chiffrés au repos | `faces.bin` est chiffré en AES-256-GCM (nonce aléatoire de 96 bits par écriture, en-tête authentifié). Fichiers créés en mode 0600 | même test |
| Suppression d'une personne | `memento delete-person <id>` efface les gabarits, les lignes du journal de reconnaissance et la fiche dans le graphe. `--keep-in-graph` conserve la fiche texte | `tests/test_app.py::test_delete_person_removes_embeddings_log_and_graph` |
| Journal local des reconnaissances | `events.sqlite` : identifiant, type, heure de début et de fin, score. Consultable avec `memento log`. Pas d'image, pas de vecteur | `tests/test_vision.py` |
| Traitement local | Détection, reconnaissance, transcription, réponse et synthèse tournent sur la machine. Les seuls accès réseau sont le téléchargement initial des poids (URL et SHA-256 fixés dans le code) et, en mode `bridge`, la liaison avec l'appareil | lecture du code : `src/memento/vision/models.py`, `src/memento/audio/fast.py` |
| Chuchotement uniquement pour les proches enrôlés | Le chuchotement exige une identité stable sur plusieurs images, puis respecte un délai de 10 minutes par personne. Jamais pour un inconnu | `tests/test_vision.py`, `tests/test_app.py` |

## Clé de chiffrement

Deux modes, au choix du déployeur :

- par défaut, une clé aléatoire de 256 bits dans `faces.key`, à côté de `faces.bin`. Cela protège contre la copie isolée de `faces.bin` (sauvegarde, synchronisation), pas contre le vol du disque entier ;
- avec la variable `MEMENTO_GALLERY_PASSPHRASE`, la clé est dérivée par scrypt (n = 2^15) et n'est écrite nulle part. C'est le mode à utiliser sur un appareil qui peut être perdu.

Supprimer `faces.key` (ou oublier la phrase secrète) rend tous les gabarits illisibles.

Limite connue : `events.sqlite`, `scene.npz` et `snapshot.json` ne sont pas chiffrés par Memento. Ils contiennent des noms, des heures et des données de santé. Le dossier de données doit être placé sur un volume chiffré (LUKS, FileVault, BitLocker).

## Lecture RGPD

- **Base légale.** Article 9(2)(a) : consentement explicite. Chaque proche ou soignant enrôlé consent pour son propre visage. Pour le patient, le consentement est recueilli tant qu'il peut le donner, ou auprès de son représentant légal selon le droit national. Memento enregistre qui a consenti, pas la preuve du consentement : le formulaire signé reste à conserver par le déployeur.
- **Personnes non enrôlées.** Détecter un visage et calculer un vecteur est déjà un traitement, même transitoire. Memento le limite au strict nécessaire : le vecteur d'un inconnu vit en mémoire le temps du lissage temporel (8 images au plus) et n'est jamais écrit. L'usage visé est domestique ; dans un lieu public ou un établissement, une information visible des tiers est à prévoir par le déployeur.
- **Minimisation.** 3 à 5 photos par personne, converties en gabarits ; les photos d'enrôlement ne sont pas copiées dans le dossier de données.
- **Droits.** Accès : `memento people`, `memento log`. Effacement : `memento delete-person`. Retrait du consentement : même commande.
- **Durée de conservation.** Aucune purge automatique du journal dans cette version. À fixer par le déployeur.
- **AIPD.** Une analyse d'impact (article 35) est requise avant tout déploiement réel : données sensibles, personnes vulnérables, surveillance systématique.
- **Règlement européen sur l'IA.** L'identification biométrique à distance est classée à haut risque. Ce classement est à examiner avant mise sur le marché ; ce dépôt est un prototype de recherche sans évaluation clinique.

## Sécurité pour le patient

L'erreur la plus grave est de nommer un inconnu comme un proche. Le seuil et la marge sont réglés sur le jeu de développement pour que ce taux reste proche de zéro, au prix de proches parfois non reconnus (voir les mesures dans le README). La réponse à « qui est-ce » pour un inconnu est « Je ne reconnais pas cette personne », sans supposition.

Pour les questions de mémoire, une réponse fausse et affirmée est comptée à part (taux de réponses non étayées). Si le fait n'est pas en mémoire, Memento répond qu'il ne sait pas.

## Données de test et de démonstration

Toutes les personnes sont fictives. Les portraits de `src/memento/demo/assets/faces` sont synthétiques (sources et licences dans `SOURCE.md`). Les jeux publics de visages utilisés par le banc d'essai sont téléchargés à l'exécution, servent uniquement à l'évaluation et ne sont ni commités ni redistribués.
