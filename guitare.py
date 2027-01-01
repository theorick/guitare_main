"""Guitare dans l'air : tire des cordes avec tes mains devant la webcam et joue-les.

Installation :  python -m pip install mediapipe opencv-python numpy sounddevice
Lancement    :  python guitare_air.py            (autre camera : --camera 1)

Gestes
  - Pince (pouce + index) des DEUX mains : cree une corde entre les deux mains.
  - Ecarte / rapproche les mains : corde longue = note grave, courte = note aigue.
  - Ouvre les doigts : la corde reste accrochee en l'air.
  - Pince le bout d'une corde : tu la reprends pour l'allonger ou la deplacer.
  - Passe les doigts (main ouverte) a travers une corde : elle sonne,
    et plus tu vas vite, plus c'est fort.
  - Raccourcis une corde au minimum puis lache : elle disparait.

Touches :  C tout effacer | Z enlever la derniere | G changer de gamme
           P cacher le panneau | Q / Echap quitter
"""
import argparse
import itertools
import math
import os
import random
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

# A definir avant d'importer cv2 : sinon la webcam met longtemps a s'ouvrir.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

# --- Reglages ---------------------------------------------------------------
# Les distances sont en fraction de la largeur de l'image, les durees en secondes.
MAX_CORDES = 6
NOTE_GRAVE, NOTE_AIGUE = 40, 76        # Mi2 -> Mi5 (numeros MIDI)
LONG_MIN, LONG_MAX = 0.12, 0.80        # longueurs donnant la note la plus aigue / grave
PINCE_ON, PINCE_OFF = 0.28, 0.42       # ecart pouce-index / taille de la paume
PINCE_FIGE = 0.35                      # au-dela, les doigts s'ouvrent : la corde ne suit plus
CONFIRMATION = 2                       # images de suite avant de croire une pince / un lacher
RAYON_PRISE = 0.06                     # distance pour attraper un bout de corde
LONG_SUPPR = 0.06                      # corde lachee plus courte que ca = supprimee
LISSAGE = 0.03                         # inertie de la corde tenue
MARGE_NOTE = 0.7                       # en crans : evite d'hesiter entre deux notes voisines
MARGE_CORDE = 0.009                    # un doigt doit depasser la corde d'autant pour jouer
VITESSE_MIN, VITESSE_MAX = 0.06, 2.0   # largeurs par seconde
PAUSE_CORDE = 0.12                     # delai mini entre deux coups sur une corde
PAUSE_LACHER = 0.35                    # evite de jouer la corde qu'on vient de lacher
MAIN_PERDUE = 0.50                     # une main invisible garde sa corde ce temps-la
TROU_COUP = 0.15                       # un coup survit a un trou de suivi plus court que ca
SAUT_MAX = 0.35                        # deplacement maximal d'une main entre deux images
FPS_VOULU = 24                         # en dessous, on essaie un autre mode de camera

GAMMES = [
    ("pentatonique", (0, 3, 5, 7, 10)),   # sonne toujours bien
    ("chromatique", tuple(range(12))),    # toutes les notes
]
TONIQUE = 4                               # Mi
NOMS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
COULEURS = [(255, 60, 200), (0, 200, 255), (255, 170, 0),
            (60, 220, 60), (60, 60, 255), (0, 120, 255)]  # BGR

MODELE = Path(__file__).resolve().with_name("hand_landmarker.task")
MODELE_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/1/hand_landmarker.task")
OS_MAIN = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
           (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
           (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
BOUTS_DOIGTS = (8, 12, 16, 20)


def nom_note(midi):
    return f"{NOMS[midi % 12]}{midi // 12 - 1}"


# --- Son --------------------------------------------------------------------
def synthese_corde(midi, sr, duree=3.0):
    """Corde pincee (Karplus-Strong), calculee periode par periode."""
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    n = int(sr / freq)
    # La boucle a un retard reel de n + 0.5 echantillon : on corrige ensuite
    # par reechantillonnage pour que la note soit juste.
    ratio = freq * (n + 0.5) / sr
    total = int(sr * duree * ratio) + n + 2
    perte = 0.001 ** (1 / (freq * duree * 1.3))

    rng = np.random.default_rng(midi)
    bruit = rng.uniform(-1, 1, n)
    for _ in range(2):                                   # attaque plus douce
        bruit = 0.5 * (bruit + np.roll(bruit, 1))
    bruit -= np.roll(bruit, max(1, n // 5))              # position du mediator
    bruit -= bruit.mean()

    y = np.zeros(total + 1)
    y[1:n + 1] = bruit
    i = n + 1
    while i < len(y):
        fin = min(i + n, len(y))
        y[i:fin] = perte * 0.5 * (y[i - n:fin - n] + y[i - n - 1:fin - n - 1])
        i = fin

    son = np.interp(np.arange(int(sr * duree)) * ratio, np.arange(len(y)), y)
    son *= 0.8 / np.abs(son).max()
    fondu = int(sr * 0.2)
    son[-fondu:] *= np.linspace(1, 0, fondu)
    return son.astype(np.float32)


class Son:
    """Melangeur polyphonique. Si l'audio est indisponible, le jeu reste muet."""
    MAX_VOIX = 20

    def __init__(self):
        self.voix = []                 # [cle, echantillons, position, volume, en_fondu]
        self.verrou = threading.Lock()
        self.flux = None
        self.sr = 0
        self.notes = {}
        try:
            import sounddevice as sd
            self._ouvrir(sd)
        except Exception as e:
            print(f"Audio indisponible ({e}) : le programme tourne sans son.")

    def _preparer(self, sr):
        if sr != self.sr:
            self.notes = {m: synthese_corde(m, sr)
                          for m in range(NOTE_GRAVE, NOTE_AIGUE + 1)}
            self.sr = sr

    def _ouvrir(self, sd):
        essais = []
        for api in sd.query_hostapis():      # WASAPI : bien moins de latence
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                essais.append(api["default_output_device"])
        essais.append(None)
        erreur = None
        for sortie in essais:
            flux = None
            try:
                sr = int(sd.query_devices(sortie, "output")["default_samplerate"])
                self._preparer(sr)
                flux = sd.OutputStream(samplerate=sr, device=sortie, channels=2,
                                       dtype="float32", latency="low",
                                       callback=self._callback)
                flux.start()                 # peut echouer aussi : on essaie la suivante
                self.flux = flux
                return
            except Exception as e:
                erreur = e
                if flux:
                    flux.close(ignore_errors=True)
        raise erreur

    def jouer(self, cle, midi, volume):
        if not self.flux:
            return
        with self.verrou:
            for v in self.voix:
                if v[0] == cle:
                    v[4] = True              # etouffe la note precedente de la corde
            actives = [v for v in self.voix if not v[4]]
            for v in actives[:max(0, len(actives) - self.MAX_VOIX + 1)]:
                v[4] = True                  # trop de voix : fondu, jamais de coupure nette
            self.voix.append([cle, self.notes[midi], 0, volume, False])

    def melanger(self, n):
        sortie = np.zeros(n, dtype=np.float32)
        with self.verrou:
            restantes = []
            for v in self.voix:
                _, son, pos, volume, fondu = v
                bout = son[pos:pos + n] * volume
                if fondu:
                    bout = bout * np.linspace(1, 0, n, dtype=np.float32)[:len(bout)]
                sortie[:len(bout)] += bout
                v[2] = pos + n
                if not fondu and v[2] < len(son):
                    restantes.append(v)
            self.voix = restantes
        return np.tanh(sortie * 0.7)         # limite douce, pas de saturation

    def _callback(self, sortie, n, _temps, _statut):
        sortie[:] = self.melanger(n)[:, None]

    def fermer(self):
        if self.flux:
            try:
                self.flux.stop()
                self.flux.close()
            except Exception as e:           # ex. casque debranche en cours de jeu
                print(f"Fermeture de l'audio : {e}")
            self.flux = None


# --- Logique du jeu -----------------------------------------------------------
class Corde:
    def __init__(self, ident, a, b, couleur):
        self.id = ident
        self.bouts = [np.array(a, float), np.array(b, float)]
        self.couleur = couleur
        self.note = None
        self.dernier_coup = -9.0
        self.force = 0.0

    @property
    def longueur(self):
        return float(np.linalg.norm(self.bouts[1] - self.bouts[0]))


class Main:
    def __init__(self, pts, t):
        self.pts = pts
        self.t = self.t_avant = t
        self.pince = False
        self.doute = 0            # images de suite qui contredisent l'etat "pince"
        self.libre = False        # pince fraiche, qui peut encore creer une corde
        self.prise = None         # (corde, numero du bout) tenue par cette main
        self.cotes = {}           # (corde, doigt) -> (cote, position, instant)
        self.muettes = {}         # corde -> instant a partir duquel on peut la jouer

    @property
    def point_pince(self):
        return (self.pts[4] + self.pts[8]) / 2

    @property
    def ecart(self):
        return float(np.linalg.norm(self.pts[4] - self.pts[8]) / taille_paume(self.pts))


def taille_paume(p):
    return max(np.linalg.norm(p[0] - p[9]), 1.2 * np.linalg.norm(p[5] - p[17]), 1.0)


def sans_doublons(detections):
    """Le detecteur voit parfois deux fois la meme main : on n'en garde qu'une."""
    gardees = []
    for d in detections:
        if all(np.linalg.norm(d - g, axis=1).mean() > 0.35 * taille_paume(g)
               for g in gardees):
            gardees.append(d)
    return gardees


def distance_signee(z, a, b):
    """Distance de z a la droite a-b, avec un signe selon le cote."""
    ab = b - a
    return float((ab[0] * (z[1] - a[1]) - ab[1] * (z[0] - a[0]))
                 / max(np.linalg.norm(ab), 1e-6))


def croisement(p, q, a, b):
    """Position (0-1) sur la corde a-b ou le trajet p->q la traverse, sinon None."""
    dp, dq = distance_signee(p, a, b), distance_signee(q, a, b)
    if (dp < 0) == (dq < 0):
        return None
    ab = b - a
    z = p + (q - p) * dp / (dp - dq)
    u = float(np.dot(z - a, ab) / max(np.dot(ab, ab), 1e-9))
    return u if 0 <= u <= 1 else None


class Jeu:
    def __init__(self, largeur, son):
        self.w = largeur
        self.son = son
        self.mains, self.cordes = [], []
        self.gamme = 0
        self.compteur = 0
        self.t = None
        self.journal = deque(maxlen=9)
        self.etincelles = []      # [x, y, vx, vy, vie, couleur]

    def log(self, quoi, action, couleur=(170, 170, 170)):
        self.journal.append((quoi, action, couleur))

    def note_pour(self, longueur, actuelle=None):
        """Plus la corde est longue, plus la note est grave.

        Avec `actuelle`, on ne change de note que si on s'en eloigne nettement.
        """
        degres = GAMMES[self.gamme][1]
        notes = [m for m in range(NOTE_GRAVE, NOTE_AIGUE + 1)
                 if (m - TONIQUE) % 12 in degres]
        x = (longueur / self.w - LONG_MIN) / (LONG_MAX - LONG_MIN)
        cran = (1 - min(max(x, 0), 1)) * (len(notes) - 1)
        if actuelle in notes:
            i = notes.index(actuelle)
            # Aux extremites, la marge normale suffit : sinon elles seraient
            # difficiles a atteindre.
            marge = 0.5 if round(cran) in (0, len(notes) - 1) else MARGE_NOTE
            if abs(cran - i) <= marge:
                return actuelle
        return notes[round(cran)]

    def changer_gamme(self):
        self.gamme = (self.gamme + 1) % len(GAMMES)
        for c in self.cordes:
            c.note = self.note_pour(c.longueur)
        self.log("touche G", GAMMES[self.gamme][0])

    def supprimer(self, corde):
        self.cordes.remove(corde)
        for m in self.mains:
            m.muettes.pop(corde.id, None)
            for doigt in BOUTS_DOIGTS:
                m.cotes.pop((corde.id, doigt), None)
            if m.prise and m.prise[0] is corde:
                m.prise = None
                m.libre = False   # il faut rouvrir les doigts pour recreer une corde

    def tout_effacer(self):
        for c in list(self.cordes):
            self.supprimer(c)
        self.log("touche C", "tout efface")

    def annuler(self):
        if self.cordes:
            self.supprimer(self.cordes[-1])
            self.log("touche Z", "corde enlevee")

    def pincer_corde(self, corde, t, force, u=0.5):
        corde.dernier_coup, corde.force = t, force
        self.son.jouer(corde.id, corde.note, 0.25 + 0.75 * force)
        x, y = corde.bouts[0] + u * (corde.bouts[1] - corde.bouts[0])
        for _ in range(int(6 + 18 * force)):
            self.etincelles.append([x, y, random.uniform(-250, 250),
                                    random.uniform(-350, 50), 0.6, corde.couleur])

    # -- etapes d'une image --
    def _associer(self, detections, t):
        """Relie les mains detectees a celles deja suivies.

        On compare toutes les associations possibles (il y a tres peu de mains) :
        prendre betement la plus proche echange les mains quand elles se croisent.
        """
        detections = sans_doublons(detections)
        limite = SAUT_MAX * self.w
        # Une main perdue de vue ne doit pas voler la detection d'une main visible.
        cout = [[np.linalg.norm(m.pts - d, axis=1).mean() + 0.1 * self.w * (m.t != self.t)
                 for d in detections] for m in self.mains]
        # Pour chaque detection : les mains suivies possibles, ou None (nouvelle main).
        options = [[None] + [i for i in range(len(self.mains)) if cout[i][j] < limite]
                   for j in range(len(detections))]
        meilleur, choix = math.inf, {}
        for essai in itertools.product(*options):
            reliees = [i for i in essai if i is not None]
            if len(set(reliees)) < len(reliees):
                continue                         # une main ne peut servir qu'une fois
            total = sum(limite if i is None else cout[i][j] for j, i in enumerate(essai))
            if total < meilleur:
                meilleur = total
                choix = {i: j for j, i in enumerate(essai) if i is not None}

        gardees = []
        for i, m in enumerate(self.mains):
            j = choix.get(i)
            if j is not None:
                m.t_avant, m.t, m.pts = m.t, t, detections[j]
            elif t - m.t > MAIN_PERDUE:
                self._lacher(m, t)
                self.log("main sortie de l'image", "relache")
                continue
            gardees.append(m)
        for j, d in enumerate(detections):
            if j not in choix.values():
                gardees.append(Main(d, t))
                self.log("nouvelle main, 21 points", "suivie", (120, 255, 120))
        self.mains = gardees

    def _lacher(self, main, t):
        main.pince = main.libre = False
        if main.prise:
            corde = main.prise[0]
            main.prise = None
            main.muettes[corde.id] = t + PAUSE_LACHER
            if corde.longueur < LONG_SUPPR * self.w:
                self.supprimer(corde)
                self.log("corde trop courte", "supprimee", (120, 120, 255))

    def _attraper(self, main):
        """Prend le bout de corde le plus proche, s'il y en a un a portee."""
        tenus = {(o.prise[0].id, o.prise[1]): o for o in self.mains if o.prise}
        bouts = []
        for c in self.cordes:
            for k in (0, 1):
                tenu_par = tenus.get((c.id, k))
                if tenu_par is None or tenu_par.t != self.t:   # libre, ou main disparue
                    dist = float(np.linalg.norm(c.bouts[k] - main.point_pince))
                    bouts.append((dist, -c.id, k, c, tenu_par))
        if bouts:
            dist, _, k, corde, tenu_par = min(bouts, key=lambda b: b[:3])
            if dist < RAYON_PRISE * self.w:
                if tenu_par:
                    tenu_par.prise = None
                main.prise = (corde, k)

    def _gerer_pinces(self, t):
        for m in self.mains:
            if m.t != t:
                continue
            ecart = m.ecart
            contredit = ecart > PINCE_OFF if m.pince else ecart < PINCE_ON
            m.doute = m.doute + 1 if contredit else 0
            if m.doute < CONFIRMATION:
                continue
            m.doute = 0
            if m.pince:
                self._lacher(m, t)
            else:
                m.pince = True
                self.log(f"doigts joints, ecart {ecart:.2f}", "pince", (255, 230, 120))
                self._attraper(m)
                m.libre = m.prise is None

        # Deux mains qui pincent dans le vide : nouvelle corde.
        vides = [m for m in self.mains if m.pince and m.libre and m.t == t]
        if len(vides) != 2:
            return
        for m in vides:
            m.libre = False
        if len(self.cordes) >= MAX_CORDES:
            self.log(f"deja {MAX_CORDES} cordes", "enleves-en une (Z)", (120, 120, 255))
            return
        g, d = sorted(vides, key=lambda m: m.point_pince[0])
        utilisees = [c.couleur for c in self.cordes]
        couleur = next(c for c in COULEURS if c not in utilisees)
        self.compteur += 1
        corde = Corde(self.compteur, g.point_pince, d.point_pince, couleur)
        corde.note = self.note_pour(corde.longueur)
        self.cordes.append(corde)
        g.prise, d.prise = (corde, 0), (corde, 1)
        self.log("deux mains pincent", "nouvelle corde", (255, 255, 255))
        self.pincer_corde(corde, t, 0.3)

    def _etirer(self, t, dt):
        suivi = 1 - math.exp(-dt / LISSAGE)      # meme douceur quel que soit le fps
        tenues = {}
        for m in self.mains:
            if m.prise and m.t == t:
                corde, k = m.prise
                if m.ecart < PINCE_FIGE:
                    corde.bouts[k] += suivi * (m.point_pince - corde.bouts[k])
                tenues[corde.id] = corde
        for corde in tenues.values():
            note = self.note_pour(corde.longueur, corde.note)
            if note != corde.note and t - corde.dernier_coup > PAUSE_CORDE:
                corde.note = note
                self.log(f"longueur {corde.longueur / self.w:.2f}",
                         f"note {nom_note(note)}", corde.couleur)
                self.pincer_corde(corde, t, 0.2)

    def _gratter(self, t):
        """Une corde sonne quand un doigt passe franchement d'un cote a l'autre.

        On retient de quel cote etait chaque doigt la derniere fois qu'il etait
        clairement ecarte de la corde : un doigt qui tremble dessus ne joue pas,
        et un passage lent ou coupe par un court trou de suivi joue quand meme.
        """
        marge = MARGE_CORDE * self.w
        for m in self.mains:
            if m.t != t:
                continue
            if m.pince or t - m.t_avant > TROU_COUP:
                m.cotes.clear()
                if m.pince:
                    continue
            for corde in self.cordes:
                a, b = corde.bouts
                if corde.longueur < 1:
                    continue
                coup = None
                for doigt in BOUTS_DOIGTS:
                    q = m.pts[doigt]
                    dist = distance_signee(q, a, b)
                    if abs(dist) < marge:
                        continue
                    cle, cote = (corde.id, doigt), dist > 0
                    avant = m.cotes.get(cle)
                    m.cotes[cle] = (cote, q, t)
                    if avant is None or avant[0] == cote:
                        continue
                    u = croisement(avant[1], q, a, b)
                    vitesse = float(np.linalg.norm(q - avant[1])) / max(t - avant[2], 1e-3)
                    if u is not None and vitesse > VITESSE_MIN * self.w:
                        if coup is None or vitesse > coup[0]:
                            coup = (vitesse, u)
                if (coup is None or t - corde.dernier_coup < PAUSE_CORDE
                        or t < m.muettes.get(corde.id, 0)):
                    continue
                vitesse, u = coup
                self.pincer_corde(corde, t, min(1.0, vitesse / (VITESSE_MAX * self.w)), u)
                self.log(f"coup {vitesse:.0f} px/s",
                         f"joue {nom_note(corde.note)}", corde.couleur)

    def maj(self, detections, t):
        dt = min(t - self.t, 0.2) if self.t is not None else 1 / 30
        self._associer(detections, t)
        self.t = t
        self._gerer_pinces(t)
        self._etirer(t, dt)
        self._gratter(t)


# --- Dessin -------------------------------------------------------------------
def texte(img, s, pos, taille=0.45, couleur=(255, 255, 255), ep=1, contour=False):
    if contour:
        # Meme epaisseur, decalee : avec OpenCV 5 un texte plus epais est plus large.
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            cv2.putText(img, s, (pos[0] + dx, pos[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                        taille, (0, 0, 0), ep, cv2.LINE_AA)
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, ep, cv2.LINE_AA)


def dessiner_panneau(img, jeu, fps, ms):
    h, w = img.shape[:2]
    pw, ph = min(410, w), min(235, h)
    x0, y0 = w - pw, h - ph
    img[y0:, x0:] = (img[y0:, x0:] * 0.25).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (w - 1, h - 1), (200, 200, 200), 1)
    texte(img, "suivi en direct  (P : cacher)", (x0 + 8, y0 + 18))
    texte(img, f"{fps:.0f} fps  {ms:.0f} ms", (w - 125, y0 + 18),
          couleur=(120, 255, 120) if fps >= 20 else (90, 90, 255))
    visibles = sum(m.t == jeu.t for m in jeu.mains)
    texte(img, f"mains {visibles}   cordes {len(jeu.cordes)}/{MAX_CORDES}   "
               f"gamme {GAMMES[jeu.gamme][0]}", (x0 + 8, y0 + 40), couleur=(90, 230, 255))
    for i, (quoi, action, couleur) in enumerate(jeu.journal):
        y = y0 + 62 + i * 20
        texte(img, f"> {quoi}", (x0 + 8, y), 0.42, couleur)
        texte(img, f"-> {action}", (x0 + 235, y), 0.42)


def dessiner(img, jeu, t, dt, fps, ms, panneau=True):
    h, w = img.shape[:2]
    if panneau:                    # en premier : il ne cache ni les mains ni les cordes
        dessiner_panneau(img, jeu, fps, ms)

    for m in jeu.mains:
        if m.t != jeu.t:           # main perdue de vue : pas de squelette fige a l'ecran
            continue
        pts = [tuple(int(v) for v in p) for p in m.pts]
        for i, j in OS_MAIN:
            cv2.line(img, pts[i], pts[j], (40, 40, 255), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 4, (80, 255, 80), -1, cv2.LINE_AA)

    # Contour sombre + couleur pleine : reste lisible meme devant un mur clair.
    for c in jeu.cordes:
        a, b = c.bouts
        s = np.linspace(0, 1, 40)
        d = (b - a) / max(c.longueur, 1.0)
        age = t - c.dernier_coup
        amp = (4 + 16 * c.force) * math.exp(-3.5 * age) if 0 <= age < 2 else 0.0
        onde = amp * np.sin(np.pi * s) * math.cos(age * 70)
        ligne = a + s[:, None] * (b - a) + onde[:, None] * np.array([-d[1], d[0]])
        ligne = np.rint(ligne).astype(np.int32).reshape(-1, 1, 2)
        clair = tuple(int(v + (255 - v) * 0.6) for v in c.couleur)
        for ep, couleur in ((11, (25, 25, 25)), (7, c.couleur), (2, clair)):
            cv2.polylines(img, [ligne], False, couleur, ep, cv2.LINE_AA)
        for bout in c.bouts:
            centre = tuple(int(v) for v in bout)
            cv2.circle(img, centre, 11, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(img, centre, 9, c.couleur, -1, cv2.LINE_AA)
            cv2.circle(img, centre, 5, (255, 255, 255), -1, cv2.LINE_AA)

    vivantes = []
    for e in jeu.etincelles:
        e[0] += e[2] * dt
        e[1] += e[3] * dt
        e[3] += 900 * dt
        e[4] -= dt
        if e[4] > 0:
            cv2.circle(img, (int(e[0]), int(e[1])), 3, e[5], -1, cv2.LINE_AA)
            vivantes.append(e)
    jeu.etincelles = vivantes[-400:]

    # Nom des notes : on glisse le long de la corde pour ne pas les superposer.
    places = []
    for c in jeu.cordes:
        for u in (0.5, 0.35, 0.65, 0.2, 0.8):
            x, y = c.bouts[0] + u * (c.bouts[1] - c.bouts[0])
            pos = (min(max(int(x) - 18, 4), w - 50), min(max(int(y) - 18, 60), h - 8))
            if all(abs(pos[0] - p[0]) > 50 or abs(pos[1] - p[1]) > 28 for p in places):
                break
        places.append(pos)
        clair = tuple(int(v + (255 - v) * 0.6) for v in c.couleur)
        texte(img, nom_note(c.note), pos, 0.8, clair, 2, contour=True)

    texte(img, "Pince des 2 mains = corde | C effacer | Z annuler | G gamme | "
               "P panneau | Q quitter", (12, 26), 0.55, contour=True)


# --- Camera -------------------------------------------------------------------
class Camera:
    """Lit la webcam dans un fil a part et ne garde que l'image la plus recente."""

    def __init__(self, numero):
        self.cam = self._ouvrir(numero)
        self.image, self.instant, self.lue = None, 0.0, True
        self.panne = self.arret = False
        self.cond = threading.Condition()
        self.fil = threading.Thread(target=self._boucle, daemon=True)
        self.fil.start()

    @staticmethod
    def _regler(numero, api, mjpg):
        cam = cv2.VideoCapture(numero, api)
        if cam.isOpened():
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cam.set(cv2.CAP_PROP_FPS, 30)
            if mjpg:
                # TOUJOURS apres la taille : avec DirectShow, changer la taille
                # remet le format brut YUY2, limite a 10 images/s en 720p.
                cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        return cam

    @staticmethod
    def _mesurer(cam):
        """Vraie cadence : celle annoncee par le pilote est souvent fausse."""
        for _ in range(5):
            if not cam.read()[0]:
                return 0.0
        debut, n = time.perf_counter(), 0
        while time.perf_counter() - debut < 0.8:
            if not cam.read()[0]:
                return 0.0
            n += 1
        return n / (time.perf_counter() - debut)

    def _ouvrir(self, numero):
        if os.name == "nt":
            modes = [("Media Foundation", cv2.CAP_MSMF, False),
                     ("DirectShow MJPG", cv2.CAP_DSHOW, True)]
        else:
            modes = [("standard", cv2.CAP_ANY, True)]
        mesures = []
        for mode in modes:
            cam = self._regler(numero, *mode[1:])
            fps = self._mesurer(cam) if cam.isOpened() else 0.0
            if fps >= FPS_VOULU:
                print(f"Camera {numero} : {mode[0]}, {fps:.0f} images/s")
                return cam
            cam.release()
            if fps > 0:
                mesures.append((fps, mode))
        # Aucun mode assez rapide : on prend le meilleur.
        for fps, mode in sorted(mesures, key=lambda m: -m[0]):
            cam = self._regler(numero, *mode[1:])
            if cam.isOpened():
                print(f"Camera {numero} : {mode[0]}, {fps:.0f} images/s seulement. "
                      "Ajoute de la lumiere, ca aide souvent.")
                return cam
            cam.release()
        raise SystemExit(f"Camera {numero} introuvable ou deja utilisee. Essaie --camera 1")

    def _boucle(self):
        echecs = 0
        while not self.arret:
            ok, img = self.cam.read()
            instant = time.perf_counter()
            if ok:
                echecs = 0
                with self.cond:
                    self.image, self.instant, self.lue = img, instant, False
                    self.cond.notify()
            else:
                echecs += 1
                if echecs > 30:
                    self.panne = True
                    return
                time.sleep(0.03)

    def lire(self, attente=0.1):
        """(image, instant) si une nouvelle image est arrivee, sinon None."""
        with self.cond:
            if self.lue:
                self.cond.wait(attente)
            if self.lue:
                return None
            self.lue = True
            return self.image, self.instant

    def fermer(self):
        self.arret = True
        self.fil.join(timeout=2)
        if not self.fil.is_alive():      # liberer pendant une lecture ferait planter
            self.cam.release()


# --- Programme principal --------------------------------------------------------
def charger_modele():
    if not MODELE.exists():
        print("Premier lancement : telechargement du modele de mains de Google (~8 Mo)...")
        temporaire = MODELE.with_suffix(".part")
        try:
            urllib.request.urlretrieve(MODELE_URL, temporaire)
        except OSError as e:
            temporaire.unlink(missing_ok=True)
            raise SystemExit(f"Telechargement du modele impossible ({e}).\n"
                             f"Verifie ta connexion, ou place le fichier ici : {MODELE}")
        temporaire.replace(MODELE)
    return MODELE.read_bytes()


def creer_detecteur():
    from mediapipe.tasks.python import BaseOptions, vision
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=charger_modele()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5))


def detecter(detecteur, img, ms):
    """Liste des mains : un tableau 21 x 2 en pixels pour chacune."""
    import mediapipe as mp
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = detecteur.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
    return [np.array([(p.x * w, p.y * h) for p in m]) for m in res.hand_landmarks]


def fenetre_fermee(nom):
    try:
        return cv2.getWindowProperty(nom, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def jouer(detecteur, camera, son):
    fenetre = "Guitare dans l'air"
    cv2.namedWindow(fenetre, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(fenetre, 1280, 720)
    jeu, panneau = None, True
    debut = avant = time.perf_counter()
    fps, dernier_ms = 0.0, -1
    while True:
        nouvelle = camera.lire()
        if nouvelle:
            img, t = nouvelle
            img = cv2.flip(img, 1)                       # effet miroir
            jeu = jeu or Jeu(img.shape[1], son)
            dernier_ms = max(dernier_ms + 1, int((t - debut) * 1000))
            t0 = time.perf_counter()
            mains = detecter(detecteur, img, dernier_ms)
            ms = (time.perf_counter() - t0) * 1000
            jeu.maj(mains, t)
            dt, avant = max(t - avant, 1e-3), t
            fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt     # vrai fps, sans plancher
            dessiner(img, jeu, t, min(dt, 0.1), fps, ms, panneau)
            cv2.imshow(fenetre, img)
        elif camera.panne or time.perf_counter() - max(avant, debut) > 5:
            raise SystemExit("La camera n'envoie plus d'image.")

        # Les touches marchent aussi en majuscules (verrouillage majuscule).
        touche = chr(cv2.waitKey(1) & 0xFF).lower()
        if touche in ("q", "\x1b") or (jeu and fenetre_fermee(fenetre)):
            return
        if touche == "p":
            panneau = not panneau
        elif jeu and touche == "c":
            jeu.tout_effacer()
        elif jeu and touche == "z":
            jeu.annuler()
        elif jeu and touche == "g":
            jeu.changer_gamme()


def main():
    parser = argparse.ArgumentParser(description="Guitare dans l'air")
    parser.add_argument("--camera", type=int, default=0, help="numero de la camera")
    args = parser.parse_args()

    # Chaque ressource est liberee meme si la suivante n'arrive pas a s'ouvrir.
    with creer_detecteur() as detecteur:
        son = Son()
        try:
            camera = Camera(args.camera)
            try:
                jouer(detecteur, camera, son)
            finally:
                camera.fermer()
                cv2.destroyAllWindows()
        except KeyboardInterrupt:
            pass
        finally:
            son.fermer()


if __name__ == "__main__":
    main()