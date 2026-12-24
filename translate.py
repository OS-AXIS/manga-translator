"""Traduction : Claude voit la planche entière et ses textes numérotés, et rend un JSON strict."""
import base64
import io
import json
import os
import subprocess
import tempfile
import threading
from math import ceil
from typing import Literal

import anthropic
from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, ValidationError

from typeset import font

MODEL = "claude-sonnet-5-6"
EFFORT = "high"  # sans cela, Sonnet 5.6 réfléchit moins (« medium »)
MEMORY = 200  # répliques déjà traduites rappelées à chaque planche
# Claude Code attend lui-même la fin de la limite de 5 heures ; si elle est plus loin (celle de la semaine), il renonce
PATIENCE = {"CLAUDE_CODE_RETRY_WATCHDOG": "1", "CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS": str(5 * 3600 * 1000)}

SYSTEM = """Tu es traducteur et adaptateur de mangas, manhwas et manhuas pour un grand éditeur français.

Tu reçois une planche complète où chaque texte est encadré en rouge et numéroté dans l'ordre de lecture, la transcription de ces textes par un OCR, celle des planches voisines, et les répliques déjà traduites du chapitre. Plusieurs planches sont traduites en même temps : les répliques qui précèdent juste celle-ci peuvent donc manquer.

Observe d'abord la planche : qui parle, à qui, sur quel ton, ce qui se passe. Puis traduis chaque numéro.

Traduction
- Écris ce qu'un francophone dirait vraiment dans cette situation : oralité, argot, insultes, hésitations, niveau de langue propre à chaque personnage. Jamais de mot à mot.
- L'OCR peut se tromper ou oublier des signes : en cas de doute, l'image fait foi.
- Noms, surnoms, termes inventés, tutoiement ou vouvoiement : suis la fiche du chapitre, puis les répliques précédentes.
- Les textes des planches voisines servent à suivre la conversation : ne les traduis pas.
- Reste aussi concis que l'original : le texte doit tenir dans la bulle.
- Si une phrase court sur plusieurs bulles, répartis-la sur ces mêmes bulles, dans un ordre naturel en français.
- Bruits et onomatopées : l'équivalent usuel en BD française, très court (« Vlam ! », « Tap tap », « Ba-dum »), sans translittération ni explication.
- Casse, accents et ponctuation normaux du français ; le lettrage passera lui-même en capitales. Uniquement des caractères latins, plus … ♥ ♪ ★ si l'original en a.
- `fr` vide pour ce qui ne se traduit pas : filigrane ou adresse de site, numéro de page, signature, texte déjà en français.
- Le repérage est automatique et se trompe parfois : si un cadre tombe sur un visage, un objet ou un décor sans texte, `fr` vide, même si l'OCR a cru y lire quelque chose.

Champs
- `scene` : locuteur → destinataire, émotion, en quelques mots. Désigne toujours un même personnage de la même façon.
- `kind` : le ton que montrent la scène et le lettrage d'origine. dialogue ; cri (hurlé, colère, panique) ; chuchotement (voix basse, marmonnement, petit texte à côté d'une bulle) ; pensee ; narration (cartouche, voix off, panneau, écran, lettre) ; onomatopee (bruit ou effet dessiné)."""

STUDY = """Tu prépares la traduction française d'un chapitre de manga, manhwa ou manhua pour un grand éditeur.

Tu reçois ses planches en vignettes numérotées, et leurs textes transcrits par un OCR qui peut se tromper. Rédige la fiche des traducteurs : ils travaillent en même temps, chacun sur une seule planche, et n'ont qu'elle pour rester cohérents entre eux.

- Personnages : nom tel qu'il s'écrira en français, surnoms, genre, ce qui les fait reconnaître en image, façon de parler.
- Tutoiement ou vouvoiement : qui dit « tu » ou « vous » à qui, et à quelle planche cela change.
- Ce qui revient (lieux, titres, techniques, expressions, plaisanteries, suffixes comme -san ou hyung) : l'original et la traduction à employer partout.
- L'histoire en quelques phrases, avec les numéros de planche : de quoi comprendre une planche prise seule, sous-entendus compris.

Tranche quand plusieurs traductions sont possibles, mais signale ce qui reste incertain au lieu de l'inventer. Une page au plus."""


class TranslationError(Exception):
    """Message destiné à l'utilisateur."""


class AccountError(TranslationError):
    """Abonnement déconnecté ou épuisé : les planches suivantes échoueraient de la même façon."""


class Line(BaseModel):
    id: int
    scene: str  # demandé avant `fr` : Claude regarde qui parle avant de traduire
    kind: Literal["dialogue", "cri", "chuchotement", "pensee", "narration", "onomatopee"]
    fr: str


class Page(BaseModel):
    lines: list[Line]


class Sheet(BaseModel):
    fiche: str


def connected():
    """Claude Code est-il installé sur ce serveur et connecté à un compte ?"""
    try:
        return subprocess.run(["claude", "auth", "status"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Translator:
    """Un par chapitre : `study` en tire une fiche, puis les planches se traduisent en même temps.

    Sans clé, il passe par l'abonnement auquel Claude Code est connecté. `pause` reçoit alors l'heure à laquelle
    une limite atteinte sera levée, puis 0."""

    def __init__(self, key, pause, chapter):
        self.client = anthropic.Anthropic(api_key=key, max_retries=20) if key else None  # un compte récent est vite freiné
        self.pause = pause
        self.waiting = {}  # fil d'exécution -> heure de reprise
        self.system = SYSTEM
        self.texts = [[r.text or "(illisible par l’OCR)" for r in regions] for regions in chapter]
        self.lines = [[] for _ in chapter]  # répliques traduites, par planche

    def study(self, images):
        """Prépare la fiche du chapitre, jointe ensuite à chaque planche."""
        texts = "\n\n".join("\n".join([f"Planche {n}", *page]) for n, page in enumerate(self.texts, 1) if page)
        if texts:
            sheet = self.ask(STUDY, [*thumbnails(images), {"type": "text", "text": texts}], Sheet)
            self.system += f"\n\n<fiche>\n{sheet.fiche}\n</fiche>"

    def __call__(self, n, image, regions):
        """Remplit `kind` et `fr` de chaque région de la planche `n`."""
        if not regions:
            return
        context = {"repliques_precedentes": sum(self.lines[:n], [])[-MEMORY:],
                   "planches_precedentes": sum(self.texts[max(0, n - 3):n], []),
                   "planche_suivante": sum(self.texts[n + 1:n + 2], []),
                   "textes": [f"{i}. {text}" for i, text in enumerate(self.texts[n], 1)]}
        text = "\n\n".join(f"<{tag}>\n" + "\n".join(lines) + f"\n</{tag}>" for tag, lines in context.items())
        page = self.ask(self.system, [annotate(image, regions), {
            "type": "text", "text": f"Planche {n + 1} sur {len(self.texts)}\n\n{text}"}], Page)
        lines = {line.id: line for line in page.lines}
        for i, r in enumerate(regions, 1):
            if (line := lines.get(i)) and (fr := " ".join(line.fr.split())):
                r.kind, r.fr = line.kind, fr
                self.lines[n].append(f"[{line.scene}] {r.fr}")

    def ask(self, system, content, shape):
        """Réponse de Claude, conforme au modèle pydantic `shape`."""
        if not self.client:
            return self.ask_claude_code(system, content, shape)
        for _ in range(2):  # une réponse tronquée ou hors schéma ne se reproduit presque jamais
            try:
                response = self.client.messages.parse(
                    model=MODEL, max_tokens=20000, system=system, thinking={"type": "adaptive"},
                    output_config={"effort": EFFORT}, output_format=shape, messages=[{"role": "user", "content": content}])
            except ValidationError:
                continue
            if response.stop_reason == "refusal":
                raise TranslationError("Claude a refusé de traduire cette planche.")
            if response.stop_reason == "end_turn":
                return response.parsed_output
        raise TranslationError("Claude n'a pas rendu de traduction exploitable pour cette planche.")

    def wait(self, until):
        """Affiche une reprise tant qu'un appel attend : les autres peuvent déjà être repartis."""
        self.waiting[threading.get_ident()] = until
        self.pause(max(self.waiting.values()))

    def ask_claude_code(self, system, content, shape):
        """La même demande par Claude Code, sans outil ni réglage personnel, et sans trace sur le disque."""
        command = ["setpriv", "--pdeathsig", "TERM",  # arrêté avec le serveur, même s'il attend la fin d'une limite
                   "claude", "-p", "--model", MODEL, "--effort", EFFORT, "--system-prompt", system, "--tools", "",
                   "--safe-mode", "--json-schema", json.dumps(shape.model_json_schema()), "--no-session-persistence",
                   "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
        result = {}
        with tempfile.TemporaryFile("w+") as question:
            json.dump({"type": "user", "message": {"role": "user", "content": content}}, question)
            question.seek(0)
            with subprocess.Popen(command, stdin=question, stdout=subprocess.PIPE, encoding="utf-8",
                                  env=os.environ | PATIENCE) as claude:
                for line in claude.stdout:
                    event = json.loads(line)
                    self.wait(event.get("usage_limit", {}).get("resets_at", 0))
                    if event["type"] == "result":
                        result = event
        self.wait(0)
        if answer := result.get("structured_output"):
            return shape.model_validate(answer)
        said = result.get("result") or "rien d'exploitable"
        match 401 if "/login" in said else result.get("api_error_status"):
            case 401:
                raise AccountError("Claude Code n'est plus connecté : tape « claude auth login » dans le terminal du serveur.")
            case 429:
                raise AccountError(f"Limite de ton abonnement Claude atteinte : {said}")
            case 402 | 403 | 404:
                raise AccountError(f"Claude Code a répondu : {said}")
        raise TranslationError(f"Claude Code a répondu : {said}")


def annotate(image, regions):
    """Planche à la taille que Claude voit réellement, chaque texte encadré et numéroté."""
    w, h = image.size
    scale = min(1, 2576 / max(h, w))
    while ceil(w * scale / 28) * ceil(h * scale / 28) > 4784:  # au-delà, l'API réduirait l'image elle-même
        scale *= 0.99
    page = image.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(page)
    for i, r in enumerate(regions, 1):
        x1, y1, x2, y2 = (v * scale for v in r.box)
        draw.rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), outline="red")
        tag = 10 + 9 * len(str(i))
        left, top = max(0, x1 - 3 - tag), max(0, y1 - 12)
        draw.rectangle((left, top, left + tag, top + 19), fill="red")
        draw.text((left + tag / 2, top + 10), str(i), font=font("dialogue", 16), fill="white", anchor="mm")
    return encode(page)


def thumbnails(images):
    """Planches réduites et numérotées, six par image : Claude y reconnaît les personnages."""
    for start in range(0, len(images), 6):
        sheet = Image.new("RGB", (1092, 1092), "white")
        draw = ImageDraw.Draw(sheet)
        for i, image in enumerate(images[start:start + 6]):
            x, y = i % 3 * 364, i // 3 * 546
            draw.text((x + 4, y), str(start + i + 1), font=font("dialogue", 20), fill="red")
            sheet.paste(ImageOps.contain(image, (356, 516)), (x + 4, y + 26))
        yield encode(sheet)


def encode(image):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    data = base64.standard_b64encode(buffer.getvalue()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}
