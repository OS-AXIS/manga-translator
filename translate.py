"""Traduction : Claude voit la planche entière et ses textes numérotés, et rend un JSON strict."""
import base64
import io
import json
import os
import subprocess
import tempfile
from math import ceil
from typing import Literal

import anthropic
from PIL import Image, ImageDraw
from pydantic import BaseModel, ValidationError

from typeset import font

MODEL = "claude-sonnet-4-6"
MEMORY = 200  # répliques déjà traduites rappelées à chaque planche
# Claude Code attend lui-même la fin de la limite de 5 heures ; si elle est plus loin (celle de la semaine), il renonce
PATIENCE = {"CLAUDE_CODE_RETRY_WATCHDOG": "1", "CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS": str(5 * 3600 * 1000)}

SYSTEM = """Tu es traducteur et adaptateur de mangas, manhwas et manhuas pour un grand éditeur français.

Tu reçois une planche complète où chaque texte est encadré en rouge et numéroté dans l'ordre de lecture, la transcription de ces textes par un OCR, et les répliques déjà traduites du chapitre.

Observe d'abord la planche : qui parle, à qui, sur quel ton, ce qui se passe. Puis traduis chaque numéro.

Traduction
- Écris ce qu'un francophone dirait vraiment dans cette situation : oralité, argot, insultes, hésitations, niveau de langue propre à chaque personnage. Jamais de mot à mot.
- L'OCR peut se tromper ou oublier des signes : en cas de doute, l'image fait foi.
- Garde les noms, les surnoms, les termes inventés et le tutoiement ou le vouvoiement cohérents avec les répliques précédentes.
- Reste aussi concis que l'original : le texte doit tenir dans la bulle.
- Si une phrase court sur plusieurs bulles, répartis-la sur ces mêmes bulles, dans un ordre naturel en français.
- Bruits et onomatopées : l'équivalent usuel en BD française, très court (« Vlam ! », « Tap tap », « Ba-dum »), sans translittération ni explication.
- Casse, accents et ponctuation normaux du français ; le lettrage passera lui-même en capitales. Uniquement des caractères latins, plus … ♥ ♪ ★ si l'original en a.
- `fr` vide pour ce qui ne se traduit pas : filigrane ou adresse de site, numéro de page, signature, texte déjà en français.
- Le repérage est automatique et se trompe parfois : si un cadre tombe sur un visage, un objet ou un décor sans texte, `fr` vide, même si l'OCR a cru y lire quelque chose.

Champs
- `scene` : locuteur → destinataire, émotion, en quelques mots. Désigne toujours un même personnage de la même façon.
- `kind` : le ton que montrent la scène et le lettrage d'origine. dialogue ; cri (hurlé, colère, panique) ; chuchotement (voix basse, marmonnement, petit texte à côté d'une bulle) ; pensee ; narration (cartouche, voix off, panneau, écran, lettre) ; onomatopee (bruit ou effet dessiné)."""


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


def connected():
    """Claude Code est-il installé sur ce serveur et connecté à un compte ?"""
    try:
        return subprocess.run(["claude", "auth", "status"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Translator:
    """Un par chapitre : il se souvient des répliques d'une planche à l'autre.

    Sans clé, il passe par l'abonnement auquel Claude Code est connecté. `pause` reçoit alors l'heure à laquelle
    une limite atteinte sera levée, puis 0."""

    def __init__(self, key, pause):
        self.client = anthropic.Anthropic(api_key=key, max_retries=5) if key else None
        self.pause = pause
        self.memory = []

    def __call__(self, img, regions):
        """Remplit `kind` et `fr` de chaque région."""
        if not regions:
            return
        texts = "\n".join(f"{i}. {r.text or '(illisible par l’OCR)'}" for i, r in enumerate(regions, 1))
        memory = "\n".join(self.memory[-MEMORY:]) or "(début du chapitre)"
        lines = {line.id: line for line in self.ask([
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": annotate(img, regions)}},
            {"type": "text", "text": f"<repliques_precedentes>\n{memory}\n</repliques_precedentes>\n\n"
                                     f"<textes>\n{texts}\n</textes>"}])}
        for i, r in enumerate(regions, 1):
            if (line := lines.get(i)) and (fr := " ".join(line.fr.split())):
                r.kind, r.fr = line.kind, fr
                self.memory.append(f"[{line.scene}] {r.fr}")

    def ask(self, content):
        if not self.client:
            return self.ask_claude_code(content)
        for _ in range(2):  # une réponse tronquée ou hors schéma ne se reproduit presque jamais
            try:
                response = self.client.messages.parse(
                    model=MODEL, max_tokens=16000, system=SYSTEM, thinking={"type": "adaptive"}, output_format=Page,
                    messages=[{"role": "user", "content": content}])
            except ValidationError:
                continue
            if response.stop_reason == "refusal":
                raise TranslationError("Claude a refusé de traduire cette planche.")
            if response.stop_reason == "end_turn":
                return response.parsed_output.lines
        raise TranslationError("Claude n'a pas rendu de traduction exploitable pour cette planche.")

    def ask_claude_code(self, content):
        """La même demande par Claude Code, sans outil ni réglage personnel, et sans trace sur le disque."""
        command = ["claude", "-p", "--model", MODEL, "--system-prompt", SYSTEM, "--tools", "", "--safe-mode",
                   "--json-schema", json.dumps(Page.model_json_schema()), "--no-session-persistence",
                   "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
        result = {}
        with tempfile.TemporaryFile("w+") as question:
            json.dump({"type": "user", "message": {"role": "user", "content": content}}, question)
            question.seek(0)
            with subprocess.Popen(command, stdin=question, stdout=subprocess.PIPE, encoding="utf-8",
                                  env=os.environ | PATIENCE) as claude:
                for line in claude.stdout:
                    event = json.loads(line)
                    self.pause(event.get("usage_limit", {}).get("resets_at", 0))
                    if event["type"] == "result":
                        result = event
        if answer := result.get("structured_output"):
            return Page.model_validate(answer).lines
        said = result.get("result") or "rien d'exploitable"
        match 401 if "/login" in said else result.get("api_error_status"):
            case 401:
                raise AccountError("Claude Code n'est plus connecté : tape « claude auth login » dans le terminal du serveur.")
            case 429:
                raise AccountError(f"Limite de ton abonnement Claude atteinte : {said}")
            case 402 | 403 | 404:
                raise AccountError(f"Claude Code a répondu : {said}")
        raise TranslationError(f"Claude Code a répondu : {said}")


def annotate(img, regions):
    """Planche à la taille que Claude voit réellement, chaque texte encadré et numéroté -> JPEG en base64."""
    h, w = img.shape[:2]
    scale = min(1, 1568 / max(h, w))
    while ceil(w * scale / 28) * ceil(h * scale / 28) > 1568:  # au-delà, l'API réduirait l'image elle-même
        scale *= 0.99
    page = Image.fromarray(img).resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(page)
    for i, r in enumerate(regions, 1):
        x1, y1, x2, y2 = (v * scale for v in r.box)
        draw.rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), outline="red")
        tag = 10 + 9 * len(str(i))
        left, top = max(0, x1 - 3 - tag), max(0, y1 - 12)
        draw.rectangle((left, top, left + tag, top + 19), fill="red")
        draw.text((left + tag / 2, top + 10), str(i), font=font("dialogue", 16), fill="white", anchor="mm")
    buffer = io.BytesIO()
    page.save(buffer, "JPEG", quality=90)
    return base64.standard_b64encode(buffer.getvalue()).decode()
