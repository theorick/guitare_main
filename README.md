# Guitare dans l'air

> Ce dossier contient aussi `boule_de_feu.py`, une boule de feu entre les mains : voir [Bonus : boule de feu](#bonus--boule-de-feu).

Tire des cordes avec tes mains devant la webcam, puis joue-les en passant les doigts à travers.

Le programme suit tes deux mains avec [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), affiche les cordes par-dessus l'image de la caméra et synthétise le son en direct. Plus une corde est longue, plus sa note est grave.

## Installation

Il faut Python 3, une webcam et de quoi écouter le son (casque ou haut-parleurs).

```
python -m pip install mediapipe opencv-python numpy sounddevice
```

Si `pip` ne trouve pas de version de `mediapipe`, ta version de Python est sans doute trop récente ou trop ancienne : regarde celles qui sont prises en charge sur [la page PyPI de mediapipe](https://pypi.org/project/mediapipe/).

## Lancement

```
python guitare_air.py
```

Avec une autre caméra :

```
python guitare_air.py --camera 1
```

Au premier lancement, le programme télécharge le modèle de détection des mains de Google (environ 8 Mo) et l'enregistre à côté du script sous le nom `hand_landmarker.task`. Ensuite, il n'a plus besoin de connexion. Les images de la webcam sont analysées sur ton ordinateur et ne sont pas enregistrées.

## Jouer

| Geste | Effet |
| --- | --- |
| Pincer (pouce + index) des deux mains, dans le vide | Crée une corde entre les deux mains |
| Écarter ou rapprocher les mains en pinçant | Note plus grave ou plus aiguë |
| Ouvrir les doigts | La corde reste accrochée en l'air |
| Pincer le bout d'une corde | La reprend pour l'allonger ou la déplacer |
| Passer les doigts, main ouverte, à travers une corde | La fait sonner : plus le geste est rapide, plus c'est fort |
| Raccourcir une corde au minimum, puis lâcher | La supprime |

On peut avoir jusqu'à 6 cordes en même temps. Les notes vont de Mi2 à Mi5 et s'affichent en notation anglaise (`E2` = Mi2).

### Touches

La fenêtre du jeu doit être au premier plan.

| Touche | Effet |
| --- | --- |
| `C` | Effacer toutes les cordes |
| `Z` | Enlever la dernière corde |
| `G` | Changer de gamme |
| `P` | Afficher ou cacher le panneau de suivi |
| `Q` ou `Échap` | Quitter |

### Gammes

- **Pentatonique** (mineure de Mi, par défaut) : les notes vont toujours bien ensemble.
- **Chromatique** : tous les demi-tons.

Changer de gamme réaccorde aussi les cordes déjà posées.

## En cas de problème

| Problème | À essayer |
| --- | --- |
| « Camera introuvable ou deja utilisee » | Ferme les autres applications qui utilisent la webcam, ou essaie `--camera 1` |
| Image saccadée, « images/s seulement » | Ajoute de la lumière : beaucoup de webcams ralentissent dans la pénombre |
| « Audio indisponible » | Le jeu continue sans son. Vérifie la sortie audio par défaut, puis relance. Sous Linux, il faut aussi installer PortAudio |
| Le son arrive en retard | Évite les casques Bluetooth, qui ajoutent de la latence |
| « Telechargement du modele impossible » | Télécharge [le modèle](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) à la main et place-le à côté du script |
| Les pinces sont mal détectées | Garde les mains entières dans l'image, bien éclairées, et rouvre franchement les doigts entre deux pinces |

Le panneau en bas à droite aide au diagnostic : il affiche les images par seconde, le temps de détection, le nombre de mains vues et les derniers gestes reconnus.

## Réglages

Les constantes sont regroupées en haut de `guitare_air.py`. Les distances sont en fraction de la largeur de l'image et les durées en secondes.

| Constante | Rôle |
| --- | --- |
| `NOTE_GRAVE`, `NOTE_AIGUE` | Étendue des notes, en numéros MIDI |
| `LONG_MIN`, `LONG_MAX` | Longueurs de corde donnant la note la plus aiguë et la plus grave |
| `PINCE_ON`, `PINCE_OFF` | Seuils pour fermer et ouvrir une pince. Augmente `PINCE_ON` si tes pinces ne sont pas vues, en restant sous `PINCE_OFF` |
| `RAYON_PRISE` | Distance pour attraper le bout d'une corde |
| `VITESSE_MIN`, `VITESSE_MAX` | Vitesse minimale pour jouer, et vitesse donnant le volume maximal |
| `GAMMES`, `TONIQUE` | Gammes disponibles et leur note de départ |
| `MAX_CORDES` | Nombre de cordes. Au-delà de 6, ajoute aussi des couleurs dans `COULEURS` |

## Bonus : boule de feu

Même installation, et le même modèle de mains (téléchargé au premier lancement s'il manque) :

```
python boule_de_feu.py
```

| Geste | Effet |
| --- | --- |
| Rapprocher les deux mains ouvertes | Allume la boule |
| Écarter les mains | La fait grossir |
| Bouger vite les deux mains dans la même direction | La lance : elle explose au bord de l'image |
| Fermer les deux poings | La fait exploser sur place |

| Touche | Effet |
| --- | --- |
| `H` | Cacher l'aide, pour filmer |
| `S` | Afficher ou cacher le squelette des mains |
| `Espace` | Faire exploser la boule |
| `Q` ou `Échap` | Quitter |

L'explosion produit un flash lumineux : préviens les personnes sensibles si tu publies une vidéo.

Si un geste passe mal, change `ALLUMAGE` (plus grand = s'allume plus facilement), `VITESSE_LANCER` (plus petit = se lance plus facilement) ou `POING` (plus grand = poings reconnus plus facilement) en haut du script. Si l'image rame, baisse `HAUTEUR_FEU`.

## Fonctionnement de la guitare

1. **Caméra** : un fil d'exécution séparé lit la webcam et ne garde que la dernière image, pour limiter le retard.
2. **Mains** : MediaPipe repère 21 points par main, et le programme suit chaque main d'une image à l'autre.
3. **Jeu** : l'écart entre le pouce et l'index détecte les pinces. Une corde sonne quand un doigt passe d'un côté à l'autre.
4. **Son** : chaque note est une corde pincée synthétisée avec l'algorithme de Karplus-Strong, calculée au démarrage.
