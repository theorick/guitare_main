"""Boule de feu : fais naitre une boule de feu entre tes mains devant la webcam.

Installation :  python -m pip install mediapipe opencv-python numpy sounddevice
Lancement    :  python boule_de_feu.py            (autre camera : --camera 1)

Gestes
  - Rapproche tes deux mains ouvertes : la boule s'allume.
  - Ecarte les mains : elle grossit.
  - Bouge vite les deux mains ensemble : tu la lances, elle explose au bord.
  - Ferme les deux poings : elle explose sur place.

Touches :  H cacher l'aide (pour filmer) | S squelette des mains
           Espace faire exploser | Q / Echap quitter
"""
import argparse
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
ALLUMAGE = 2.6                         # ecart entre les mains / taille de la paume
TAILLE_BOULE = 0.33                    # rayon de la boule / ecart entre les mains
RAYON_MIN, RAYON_MAX = 0.035, 0.20
LISSAGE = 0.05                         # inertie de la boule tenue
POING = 1.25                           # en dessous, la main est consideree fermee
CONFIRMATION = 3                       # images de suite avant de croire a des poings
VITESSE_LANCER = 1.5                   # largeurs par seconde
AGE_LANCER = 0.4                       # une boule toute neuve ne part pas par accident
MAINS_PERDUES = 0.5                    # sans les deux mains, la boule s'eteint apres ca
PAUSE = 0.8                            # delai avant de pouvoir rallumer une boule
VOL_MAX = 1.5                          # une boule lancee explose au plus tard apres ca
HAUTEUR_FEU = 200                      # finesse des flammes (baisser si ca rame)
AMBIANCE = 0.55                        # luminosite du decor quand le feu brule
FPS_VOULU = 24                         # en dessous, on essaie un autre mode de camera

MODELE = Path(__file__).resolve().with_name("hand_landmarker.task")
MODELE_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/1/hand_landmarker.task")
OS_MAIN = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
           (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
           (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))


# --- Son --------------------------------------------------------------------
def bruit_filtre(n, sr, grave, aigu, graine):
    """Bruit limite a une bande de frequences. Il boucle sans claquement."""
    rng = np.random.default_rng(graine)
    f = np.fft.rfftfreq(n, 1 / sr)
    spectre = np.fft.rfft(rng.normal(size=n))
    spectre *= (f > grave) / (1 + (f / aigu) ** 2)
    son = np.fft.irfft(spectre, n)
    return son / np.abs(son).max()


def son_feu(sr):
    n = 4 * sr
    son = 0.7 * bruit_filtre(n, sr, 30, 180, 1)
    rng = np.random.default_rng(2)
    craquement = np.exp(-np.arange(int(sr * 0.012)) / (sr * 0.002))
    for debut in rng.integers(0, n - len(craquement), 70):
        son[debut:debut + len(craquement)] += (
            rng.uniform(0.1, 0.5) * craquement * rng.uniform(-1, 1, len(craquement)))
    return (0.6 * son).astype(np.float32)


def son_souffle(sr):
    n = int(sr * 0.6)
    x = np.linspace(0, 1, n)
    return (0.6 * bruit_filtre(n, sr, 80, 900, 3)
            * np.sin(np.pi * x ** 0.6) ** 2).astype(np.float32)


def son_explosion(sr):
    n = int(sr * 1.8)
    t = np.arange(n) / sr
    grave = np.sin(2 * np.pi * (38 * t + 60 * 0.12 * (1 - np.exp(-t / 0.12))))
    son = (0.9 * grave * np.exp(-t / 0.4)
           + 0.8 * bruit_filtre(n, sr, 30, 2500, 4) * np.exp(-t / 0.09)
           + 0.9 * bruit_filtre(n, sr, 30, 250, 5) * np.exp(-t / 0.45))
    son *= np.minimum(1, t / 0.002) * np.minimum(1, (t[-1] - t) / 0.1)
    return son.astype(np.float32)


class Son:
    """Grondement continu + bruitages. Sans sortie audio, le programme reste muet."""

    def __init__(self):
        self.verrou = threading.Lock()
        self.flux = None
        self.voix = []                 # [echantillons, position, volume]
        self.intensite = 0.0           # volume voulu du grondement (0-1)
        self.volume = 0.0
        self.position = 0
        try:
            import sounddevice as sd
            self._ouvrir(sd)
        except Exception as e:
            print(f"Audio indisponible ({e}) : le programme tourne sans son.")

    def _ouvrir(self, sd):
        sorties = [api["default_output_device"] for api in sd.query_hostapis()
                   if "WASAPI" in api["name"] and api["default_output_device"] >= 0]
        erreur = None
        for sortie in sorties + [None]:
            flux = None
            try:
                sr = int(sd.query_devices(sortie, "output")["default_samplerate"])
                self.preparer(sr)
                flux = sd.OutputStream(samplerate=sr, device=sortie, channels=2,
                                       dtype="float32", latency="low",
                                       callback=self._callback)
                flux.start()
                self.flux = flux
                return
            except Exception as e:
                erreur = e
                if flux:
                    flux.close(ignore_errors=True)
        raise erreur

    def preparer(self, sr):
        self.feu = son_feu(sr)
        self.bruitages = {"souffle": son_souffle(sr), "explosion": son_explosion(sr)}

    def jouer(self, nom, volume):
        if self.flux:
            with self.verrou:
                self.voix = self.voix[-7:] + [[self.bruitages[nom], 0, volume]]

    def melanger(self, n):
        with self.verrou:
            cible = self.volume + 0.15 * (self.intensite - self.volume)
            indices = (self.position + np.arange(n)) % len(self.feu)
            sortie = self.feu[indices] * np.linspace(self.volume, cible, n, dtype=np.float32)
            self.volume, self.position = cible, (self.position + n) % len(self.feu)
            for v in self.voix:
                bout = v[0][v[1]:v[1] + n]
                sortie[:len(bout)] += bout * v[2]
                v[1] += n
            self.voix = [v for v in self.voix if v[1] < len(v[0])]
        return np.tanh(sortie)

    def _callback(self, sortie, n, _temps, _statut):
        sortie[:] = self.melanger(n)[:, None]

    def fermer(self):
        if self.flux:
            try:
                self.flux.stop()
                self.flux.close()
            except Exception as e:
                print(f"Fermeture de l'audio : {e}")
            self.flux = None


# --- Logique ------------------------------------------------------------------
def taille_paume(p):
    return max(np.linalg.norm(p[0] - p[9]), 1.2 * np.linalg.norm(p[5] - p[17]), 1.0)


def centre_paume(p):
    return p[[0, 5, 9, 13, 17]].mean(axis=0)


def ouverture(p):
    """Environ 1 pour un poing, presque 2 pour une main grande ouverte."""
    bouts = np.linalg.norm(p[[8, 12, 16, 20]] - p[0], axis=1).mean()
    bases = np.linalg.norm(p[[5, 9, 13, 17]] - p[0], axis=1).mean()
    return bouts / max(bases, 1.0)


def sans_doublons(detections):
    """Le detecteur voit parfois deux fois la meme main : on n'en garde qu'une."""
    gardees = []
    for d in detections:
        if all(np.linalg.norm(d - g, axis=1).mean() > 0.35 * taille_paume(g)
               for g in gardees):
            gardees.append(d)
    return gardees


class Boule:
    def __init__(self, centre, t):
        self.centre = np.array(centre, float)
        self.rayon = 1.0
        self.naissance = self.vue = t
        self.lancee = None             # instant du lancer
        self.vitesse = np.zeros(2)


class Jeu:
    def __init__(self, largeur, hauteur, son):
        self.w, self.h = largeur, hauteur
        self.son = son
        self.mains = []
        self.boule = None
        self.explosions = []           # (centre, instant, puissance 0-1)
        self.etincelles = []           # [x, y, vx, vy, vie]
        self.trajet = deque(maxlen=5)  # (instant, milieu des deux mains)
        self.poings = 0
        self.pause = -9.0
        self.t = None

    def _puissance(self):
        r = self.boule.rayon / self.w
        return min(max((r - RAYON_MIN) / (RAYON_MAX - RAYON_MIN), 0.0), 1.0)

    def exploser(self, t):
        if not self.boule:
            return
        force = 0.35 + 0.65 * self._puissance()
        x, y = self.boule.centre
        self.explosions.append((self.boule.centre.copy(), t, force))
        for _ in range(int(260 * force)):
            angle = random.uniform(0, 2 * math.pi)
            v = self.w * force * random.uniform(0.1, 1.1)
            self.etincelles.append([x, y, v * math.cos(angle), v * math.sin(angle),
                                    random.uniform(0.4, 1.3)])
        self.son.jouer("explosion", 0.5 + 0.5 * force)
        self.boule, self.pause = None, t + PAUSE

    def _lancer(self, vitesse, t):
        norme = float(np.linalg.norm(vitesse))
        self.boule.vitesse = vitesse * min(1.0, 2.5 * self.w / max(norme, 1.0))
        self.boule.lancee = t
        self.son.jouer("souffle", 1.0)

    def _elan(self):
        """Vitesse du milieu des mains, ou zero si le mouvement n'est pas franc.

        Il faut plusieurs images de suite dans la meme direction : un simple saut
        du detecteur ne doit pas lancer la boule.
        """
        if len(self.trajet) < 4:
            return np.zeros(2)
        points = list(self.trajet)[-4:]
        v = (points[-1][1] - points[0][1]) / max(points[-1][0] - points[0][0], 1e-3)
        norme = np.linalg.norm(v)
        for (ta, a), (tb, b) in zip(points, points[1:]):
            if np.dot(b - a, v) / max(tb - ta, 1e-3) < 0.35 * norme ** 2:
                return np.zeros(2)
        return v

    def maj(self, detections, t):
        dt = min(t - self.t, 0.1) if self.t is not None else 1 / 30
        self.t = t
        self.mains = sans_doublons(detections)
        deux = len(self.mains) == 2
        if deux:
            a, b = (centre_paume(m) for m in self.mains)
            milieu, ecart = (a + b) / 2, float(np.linalg.norm(a - b))
            ouvertures = [ouverture(m) for m in self.mains]
            self.trajet.append((t, milieu))
            self.poings = self.poings + 1 if max(ouvertures) < POING else 0

        if self.boule is None:
            if deux and t > self.pause and min(ouvertures) > POING:
                paume = sum(taille_paume(m) for m in self.mains) / 2
                if ecart < ALLUMAGE * paume:
                    self.boule = Boule(milieu, t)
                    self.son.jouer("souffle", 0.8)
        elif self.boule.lancee is not None:
            self._voler(t, dt)
        elif deux:
            self._tenir(milieu, ecart, t, dt)
        else:
            self._sans_mains(t, dt)

        if not deux and self.trajet and t - self.trajet[-1][0] > 0.2:
            self.trajet.clear()
            self.poings = 0
        self.explosions = [e for e in self.explosions if t - e[1] < 1.0]
        self.son.intensite = 0.3 + 0.7 * self._puissance() if self.boule else 0.0
        self._bouger_etincelles(dt)

    def _tenir(self, milieu, ecart, t, dt):
        boule = self.boule
        boule.vue = t
        suivi = 1 - math.exp(-dt / LISSAGE)
        rayon = min(max(TAILLE_BOULE * ecart, RAYON_MIN * self.w), RAYON_MAX * self.w)
        boule.centre += suivi * (milieu - boule.centre)
        boule.rayon += (1 - math.exp(-dt / 0.12)) * (rayon - boule.rayon)
        if self.poings >= CONFIRMATION:
            self.exploser(t)
            return
        elan = self._elan()
        if t - boule.naissance > AGE_LANCER and np.linalg.norm(elan) > VITESSE_LANCER * self.w:
            self._lancer(elan, t)

    def _sans_mains(self, t, dt):
        # Un geste rapide est flou : les mains disparaissent souvent en plein lancer.
        elan = self._elan()
        if (t - self.boule.naissance > AGE_LANCER
                and np.linalg.norm(elan) > 0.7 * VITESSE_LANCER * self.w):
            self._lancer(elan, t)
        elif t - self.boule.vue > MAINS_PERDUES:
            self.boule.rayon *= math.exp(-dt / 0.15)
            if self.boule.rayon < 0.01 * self.w:
                self.boule, self.pause = None, t + 0.2

    def _voler(self, t, dt):
        boule = self.boule
        boule.vitesse[1] += 0.5 * self.w * dt
        boule.centre += boule.vitesse * dt
        x, y = boule.centre
        if not (0 < x < self.w and 0 < y < self.h) or t - boule.lancee > VOL_MAX:
            boule.centre = np.clip(boule.centre, 0, (self.w, self.h)).astype(float)
            self.exploser(t)

    def _bouger_etincelles(self, dt):
        if self.boule:                 # petites braises qui montent
            x, y = self.boule.centre
            r = self.boule.rayon
            voulu = (15 + 45 * self._puissance()) * dt
            for _ in range(int(voulu + random.random())):
                self.etincelles.append([x + random.uniform(-r, r), y + random.uniform(-r, r),
                                        random.uniform(-0.6, 0.6) * r,
                                        random.uniform(-3.5, -1) * r,
                                        random.uniform(0.4, 1.0)])
        frein = math.exp(-1.5 * dt)
        for e in self.etincelles:
            e[0] += e[2] * dt
            e[1] += e[3] * dt
            e[2] *= frein
            e[3] = e[3] * frein + 0.25 * self.w * dt
            e[4] -= dt
        self.etincelles = [e for e in self.etincelles if e[4] > 0][-600:]


# --- Dessin -------------------------------------------------------------------
def palette_feu():
    """Couleur BGR selon la chaleur : noir, rouge, orange, jaune, presque blanc."""
    x = np.arange(256)
    etapes = (0, 50, 110, 170, 225, 255)
    bgr = ((0, 0, 0, 20, 110, 215), (0, 12, 85, 185, 240, 255), (0, 130, 245, 255, 255, 255))
    lut = np.stack([np.interp(x, etapes, canal) for canal in bgr], axis=1)
    return lut.astype(np.uint8).reshape(256, 1, 3)


class Feu:
    """Champ de chaleur en basse definition, agrandi puis colore sur l'image."""

    def __init__(self, largeur, hauteur):
        self.h = min(HAUTEUR_FEU, hauteur)
        self.echelle = self.h / hauteur
        self.w = max(1, round(largeur * self.echelle))
        self.chaleur = np.zeros((self.h, self.w), np.float32)
        self.y, self.x = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.lut = palette_feu()
        self.bruits = [self._texture(g, finesse) for g, finesse in ((1, 9), (2, 4), (3, 9))]

    @staticmethod
    def _texture(graine, finesse, cote=512):
        """Bruit doux qui se repete sans couture, entre -1 et 1 environ."""
        f = np.fft.fftfreq(cote)
        filtre = np.exp(-2 * (np.pi * finesse) ** 2 * (f[:, None] ** 2 + f[None] ** 2))
        bruit = np.random.default_rng(graine).normal(size=(cote, cote))
        bruit = np.fft.ifft2(np.fft.fft2(bruit) * filtre).real
        return np.clip(bruit / (2 * bruit.std()), -1, 1).astype(np.float32)

    def _bruit(self, i, dx, dy):
        texture = self.bruits[i]
        lignes = (np.arange(self.h) + int(dy)) % len(texture)
        colonnes = (np.arange(self.w) + int(dx)) % len(texture)
        return texture[lignes[:, None], colonnes]

    def _source(self, centre, rayon, t):
        cx, cy = centre * self.echelle
        r = max(rayon * self.echelle, 1.0)
        d = np.sqrt((self.x - cx) ** 2 + (self.y - cy) ** 2) / r
        d += 0.30 * self._bruit(0, 0, 90 * t) + 0.22 * self._bruit(1, 40 * t, 140 * t)
        np.maximum(self.chaleur, np.clip(1.45 - 1.15 * d, 0, 1), out=self.chaleur)

    def maj(self, jeu, t, dt):
        # Les flammes montent en ondulant et refroidissent.
        ondule = self._bruit(2, 0, 70 * t)
        montee = 0.55 * self.h * dt
        self.chaleur = cv2.remap(
            self.chaleur, self.x + 60 * dt * ondule,
            self.y + montee * (1 + 0.6 * self._bruit(0, 200, 50 * t)),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.chaleur *= math.exp(-2.6 * dt)
        self.chaleur = np.maximum(self.chaleur - 0.45 * dt, 0)
        if jeu.boule:
            self._source(jeu.boule.centre, jeu.boule.rayon, t)
        for centre, debut, force in jeu.explosions:
            age = t - debut
            if age < 0.28:
                self._source(centre, 0.30 * jeu.w * force * (1 - math.exp(-(age + 0.02) / 0.07)), t)

    def appliquer(self, img):
        """Assombrit le decor, l'eclaire en orange pres du feu, puis ajoute les flammes."""
        pic = float(self.chaleur.max())
        if pic < 0.02:
            return img
        taille = (img.shape[1], img.shape[0])
        chaleur = (self.chaleur * 255).astype(np.uint8)
        lueur = cv2.GaussianBlur(cv2.resize(self.chaleur, None, fx=0.25, fy=0.25,
                                            interpolation=cv2.INTER_AREA), (0, 0), 9)
        lueur = cv2.resize(lueur, (self.w, self.h))[:, :, None]
        ambiance = 1 - (1 - AMBIANCE) * min(1.0, 2 * pic)
        gain = ambiance + lueur * np.array([0.3, 1.3, 2.8], np.float32)
        gain *= 1 - 0.9 * self.chaleur[:, :, None]           # la flamme cache le decor
        gain = np.clip(gain * 128, 0, 255).astype(np.uint8)
        img = cv2.multiply(img, cv2.resize(gain, taille), scale=1 / 128)
        chaleur = cv2.resize(chaleur, taille, interpolation=cv2.INTER_CUBIC)
        return cv2.add(img, cv2.applyColorMap(chaleur, self.lut))


def texte(img, s, pos, taille=0.55):
    # Contour decale, meme epaisseur : avec OpenCV 5 un texte plus epais est plus large.
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
        couleur = (0, 0, 0) if dx or dy else (255, 255, 255)
        cv2.putText(img, s, (pos[0] + dx, pos[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                    taille, couleur, 1, cv2.LINE_AA)


def dessiner(img, jeu, feu, t, dt, fps, aide=True, squelette=False):
    h, w = img.shape[:2]
    if squelette:
        for m in jeu.mains:
            pts = [tuple(int(v) for v in p) for p in m]
            for i, j in OS_MAIN:
                cv2.line(img, pts[i], pts[j], (0, 140, 255), 2, cv2.LINE_AA)

    feu.maj(jeu, t, dt)
    img = feu.appliquer(img)

    if jeu.etincelles:             # sur un calque : elles eclairent, sans jamais assombrir
        calque = np.zeros_like(img)
        for x, y, vx, vy, vie in jeu.etincelles:
            chaud = min(1.0, vie)
            couleur = (int(120 * chaud ** 2), int(60 + 180 * chaud), 255)
            cv2.line(calque, (int(x), int(y)), (int(x - 0.025 * vx), int(y - 0.025 * vy)),
                     couleur, 2, cv2.LINE_AA)
        img = cv2.max(img, calque)

    for centre, debut, force in jeu.explosions:
        age = t - debut
        if age < 0.12:                                       # eclair
            img = cv2.convertScaleAbs(img, alpha=1, beta=100 * force * (1 - age / 0.12))
        if age < 0.4:                                        # onde de choc + secousse
            reste = 1 - age / 0.4
            cv2.circle(img, tuple(int(v) for v in centre), int(w * force * age * 1.6),
                       (140, 210, 255), max(1, int(10 * reste)), cv2.LINE_AA)
            amp = 0.014 * w * force * reste
            decalage = np.float32([[1, 0, random.uniform(-amp, amp)],
                                   [0, 1, random.uniform(-amp, amp)]])
            img = cv2.warpAffine(img, decalage, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if aide:
        texte(img, "Rapproche les mains = feu | Ecarte = grossir | Geste vif = lancer | "
                   "Poings = exploser", (12, 26))
        texte(img, f"H cacher l'aide | S squelette | Espace exploser | Q quitter     "
                   f"{fps:.0f} fps   mains {len(jeu.mains)}", (12, h - 14), 0.5)
    return img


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
            if mjpg:                   # toujours apres la taille, sinon DirectShow l'oublie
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
        if not self.fil.is_alive():    # liberer pendant une lecture ferait planter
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
    fenetre = "Boule de feu"
    cv2.namedWindow(fenetre, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(fenetre, 1280, 720)
    jeu = feu = None
    aide, squelette = True, False
    debut = avant = time.perf_counter()
    fps, dernier_ms = 0.0, -1
    while True:
        nouvelle = camera.lire()
        if nouvelle:
            img, t = nouvelle
            img = cv2.flip(img, 1)                       # effet miroir
            if jeu is None:
                h, w = img.shape[:2]
                jeu, feu = Jeu(w, h, son), Feu(w, h)
            dernier_ms = max(dernier_ms + 1, int((t - debut) * 1000))
            jeu.maj(detecter(detecteur, img, dernier_ms), t)
            dt, avant = max(t - avant, 1e-3), t
            fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt
            img = dessiner(img, jeu, feu, t, min(dt, 0.1), fps, aide, squelette)
            cv2.imshow(fenetre, img)
        elif camera.panne or time.perf_counter() - max(avant, debut) > 5:
            raise SystemExit("La camera n'envoie plus d'image.")

        touche = chr(cv2.waitKey(1) & 0xFF).lower()
        if touche in ("q", "\x1b") or (jeu and fenetre_fermee(fenetre)):
            return
        if touche == "h":
            aide = not aide
        elif touche == "s":
            squelette = not squelette
        elif touche == " " and jeu:
            jeu.exploser(jeu.t)


def main():
    parser = argparse.ArgumentParser(description="Boule de feu entre les mains")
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
