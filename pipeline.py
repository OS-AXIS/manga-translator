"""Enchaînement d'un chapitre : planches, détection, OCR, traduction, effacement, lettrage."""
import logging
import queue
import secrets
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import anthropic
import numpy as np
import torch
from PIL import Image

import pages
import typeset
from detect import Detector, reading_order
from inpaint import Eraser
from ocr import Reader
from scraper import ScrapeError, scrape
from translate import AccountError, TranslationError, Translator

DATA = Path(__file__).parent / "data"
AHEAD = 3  # planches lues d'avance pendant que Claude traduit

log = logging.getLogger("manga")
jobs = {}  # shortcut: chapitres oubliés au redémarrage (leurs images restent dans data/), une base si on veut un historique
waiting_list = queue.Queue()


@dataclass
class Job:
    key: str
    url: str
    uploads: list  # (nom, octets)
    layout: str  # auto, manga, webtoon
    id: str = field(default_factory=lambda: secrets.token_urlsafe(12))
    state: str = "attente"  # attente, travail, fini, erreur
    step: str = "En attente du serveur"
    done: int = 0
    total: int = 0
    webtoon: bool = False
    rtl: bool = True  # sens de lecture
    pages: list = field(default_factory=list)  # {w, h, ready, error}
    resume: int = 0  # heure Unix à laquelle la limite de l'abonnement sera levée, 0 s'il n'y a rien à attendre
    error: str = ""

    def file(self, n):
        return DATA / self.id / f"{n:04d}.jpg"

    def report(self, step, done, total):
        self.step, self.done, self.total = step, done, total


@cache
def models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log.warning("Aucun GPU utilisable : compter plusieurs minutes par planche.")
    log.info("Chargement des modèles…")
    loaded = Detector(device), Reader(device, torch.bfloat16), Eraser(device, torch.bfloat16)
    log.info("Modèles prêts.")
    return loaded


def run(job):
    job.step = "Chargement des modèles"  # immédiat s'ils le sont déjà
    detector, reader, eraser = models()
    if job.uploads:
        files = [data for _, data in sorted(job.uploads, key=lambda f: pages.natural(f[0]))]
    else:
        files = scrape(job.url, job.report)
    images = [pages.load(data) for data in files]
    job.webtoon = job.layout == "webtoon" or job.layout == "auto" and pages.is_webtoon(images)
    if job.webtoon:
        images = pages.restitch(images)
        job.rtl = False
    (DATA / job.id).mkdir(parents=True)
    job.pages = [{"w": i.width, "h": i.height, "ready": False, "error": ""} for i in images]
    job.report("Traduction des planches", 0, len(images))

    def pause(until):
        job.resume = until

    translate = Translator(job.key, pause)

    def save(n, img, error=""):
        Image.fromarray(img).save(job.file(n), quality=95, subsampling=0)
        job.pages[n].update(ready=True, error=error)
        job.done += 1

    def give_up(n, img, error):
        """Une planche en échec reste en version originale et n'arrête pas le chapitre."""
        log.exception("Planche %d", n + 1, exc_info=error)
        save(n, img, explain(error))

    def finish(n, img, regions, translated):
        try:
            translated.result()
            regions = [r for r in regions if r.fr]
            for r in regions:
                r.style = typeset.read_style(img, r)
            save(n, typeset.letter(eraser(img, regions), regions))
        except Exception as error:
            if hopeless(error):
                raise
            give_up(n, img, error)

    with ThreadPoolExecutor(1) as claude:  # un seul fil : chaque planche profite des répliques de la précédente
        started = deque()
        for n, image in enumerate(images):
            img = np.asarray(image)
            try:
                regions, panels = detector(img)
                reader(img, regions)
            except Exception as error:
                give_up(n, img, error)
                continue
            if any("가" <= c <= "힣" for r in regions for c in r.text):
                job.rtl = False  # le coréen se lit de gauche à droite, même en pages
            regions = [regions[i] for i in reading_order([r.box for r in regions], panels, job.rtl)]
            started.append((n, img, regions, claude.submit(translate, img, regions)))
            if len(started) > AHEAD:
                finish(*started.popleft())
        while started:
            finish(*started.popleft())


def hopeless(error):
    """Clé refusée, crédit épuisé ou modèle retiré : toutes les planches suivantes échoueraient de la même façon."""
    return isinstance(error, AccountError) or isinstance(error, anthropic.APIStatusError) and (
        error.status_code in (401, 402, 403, 404) or "credit balance" in str(error))


def explain(error):
    match error:
        case ScrapeError() | TranslationError():
            return str(error)
        case anthropic.AuthenticationError() | anthropic.PermissionDeniedError():
            return "Clé API Anthropic refusée : vérifie-la sur platform.claude.com."
        case anthropic.APIStatusError() if error.status_code == 402 or "credit balance" in str(error):
            return "Le crédit de ton compte Anthropic est épuisé : recharge-le sur platform.claude.com."
        case anthropic.RateLimitError():
            return "Limite de débit de ton compte Anthropic atteinte : réessaie dans quelques minutes."
        case anthropic.APIConnectionError():
            return "L'API Anthropic est injoignable depuis le serveur."
        case anthropic.APIStatusError():
            return f"Réponse de l'API Anthropic : {error.message}"
        case Image.UnidentifiedImageError():
            return "Un des fichiers n'est pas une image lisible."
        case torch.OutOfMemoryError():
            return "Mémoire du GPU saturée sur cette planche."
    return f"{type(error).__name__} : {error}"


def worker(ready):
    try:
        models()  # dès le démarrage, pour que le premier chapitre n'attende pas
    except Exception:
        log.exception("Les modèles n'ont pas pu être chargés ; nouvel essai au prochain chapitre")
    ready()
    while True:
        job = waiting_list.get()
        job.state = "travail"
        try:
            run(job)
            job.state = "fini"
        except Exception as error:
            log.exception("Chapitre interrompu")
            job.error, job.state = explain(error), "erreur"
        finally:
            job.key, job.uploads = "", []


def start(ready):
    """Lance le traitement des chapitres ; `ready` est appelé une fois les modèles chargés."""
    threading.Thread(target=worker, args=(ready,), daemon=True).start()


def submit(job):
    jobs[job.id] = job
    waiting_list.put(job)
