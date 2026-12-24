"""Vérifications sans GPU, sans réseau et sans clé : .venv/bin/python test_manga.py"""
import io
import itertools
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

import inpaint
import ocr
import pages
import pipeline
import scraper
import translate
import typeset
from detect import Region, bounds, reading_order


def drawn(text, kind, size, fill, stroke=None, glow=None, gradient=None, page=(300, 600), whole=True):
    """Page texturée portant un lettrage d'effet connu -> (image, région). `whole` : masque avec ou sans le contour."""
    noise = np.random.default_rng(0).integers(90, 130, (*page, 3), np.uint8)
    style = typeset.Style(fill, stroke, (110,) * 3, glow, soft=True, gradient=gradient)
    img = Image.fromarray(noise)
    typeset.stamp(img, typeset.render([text], kind, size, style, stroke), (300, 150))
    mask = Image.new("RGB", img.size)
    typeset.stamp(mask, typeset.render([text], kind, size, typeset.Style((255,) * 3, None, None), whole and (255,) * 3), (300, 150))
    mask = np.asarray(mask)[..., 0] > 128
    x1, y1, x2, y2 = box = bounds(mask)
    return np.asarray(img), Region(box, mask[y1:y2, x1:x2], True, kind=kind, size=size)


def close(a, b, tolerance=30):
    return np.abs(np.subtract(a, b)).max() <= tolerance


def test_effects_survive():
    red, black, yellow = (220, 20, 20), (0, 0, 0), (255, 220, 0)
    for whole in (True, False):
        style = typeset.read_style(*drawn("BAM", "onomatopee", 120, red, black, whole=whole))
        assert close(style.fill, red) and close(style.stroke, black) and style.glow is None and style.gradient is None
    style = typeset.read_style(*drawn("BAM", "onomatopee", 120, (255,) * 3, black, glow=(255, 40, 40)))
    assert style.soft and close(style.glow, (255, 40, 40), 60)
    style = typeset.read_style(*drawn("BAM", "onomatopee", 120, yellow, black, gradient=np.array([yellow, red])))
    assert close(style.gradient[0], yellow, 60) and close(style.gradient[-1], red, 60)


def bubble():
    """Bulle blanche cernée de noir, texte rouge dedans -> (image, région)."""
    img = Image.new("RGB", (400, 300), (90, 140, 200))
    ImageDraw.Draw(img).ellipse((50, 50, 350, 250), fill="white", outline="black", width=4)
    ImageDraw.Draw(img).ellipse((62, 62, 338, 238), outline="black")  # double contour
    area = Image.new("L", img.size)
    ImageDraw.Draw(area).ellipse((54, 54, 346, 246), fill=1)
    before = np.asarray(img)
    ImageDraw.Draw(img).text((200, 150), "NOOOOON…", font=typeset.font("cri", 48), fill=(210, 0, 0), anchor="mm")
    img = np.asarray(img)
    mask = (img != before).any(-1)
    mask[:, 290:] = False  # le détecteur oublie les points de suspension
    x1, y1, x2, y2 = box = bounds(mask)
    r = Region(box, mask[y1:y2, x1:x2], False, (0, 0, 400, 300), np.asarray(area) > 0, size=30, kind="cri",
               fr="Je t'ai dit de te taire, espèce d'abruti !")
    r.style = typeset.read_style(img, r)
    return img, before, r


def test_bubble_is_erased_then_lettered():
    img, before, r = bubble()
    clean = img.copy()
    assert inpaint.fill_flat(clean, r, inpaint.make_hole(r, clean.shape))
    assert (clean == before).all()  # contours et décor intacts, plus une trace de texte
    final = typeset.letter(clean, [r])
    changed = (final != clean).any(-1)
    assert changed.sum() > 2000 and not (changed & ~r.area).any()  # écrit, et rien hors de la bulle
    assert close(np.median(final[(final != 255).any(-1) & r.area], axis=0), (210, 0, 0), 60)  # toujours rouge


def test_long_word_in_narrow_bubble_is_not_lost():
    page = np.full((400, 300, 3), 255, np.uint8)
    r = Region((5, 110, 15, 150), np.ones((40, 10), bool), False, (0, 100, 18, 160), np.ones((60, 18), bool), size=12,
               kind="dialogue")
    r.style = typeset.Style((0,) * 3, (255,) * 3, (255,) * 3)
    for r.fr in ("Exceptionnellement…", "Évidemment !"):
        x1, _, x2, _ = bounds((typeset.letter(page, [r]) != page).any(-1))
        assert 0 < x1 < x2 < 300 and x2 - x1 > 60


def test_font_without_accents_keeps_every_letter():
    text, real = "Évidemment, « c’est » mon cœur… ♥", typeset.drawable
    assert typeset.writable("dialogue", text) == text  # les polices livrées savent tout écrire
    typeset.drawable = lambda kind, c: c.isascii()
    try:
        assert typeset.writable("dialogue", text) == 'Evidemment, " c\'est " mon coeur...'
    finally:
        typeset.drawable = real


def test_scattered_sfx_stays_on_its_main_side():
    page = np.full((400, 600, 3), 128, np.uint8)
    mask = np.zeros((300, 500), bool)
    mask[:120, :150] = mask[240:, 440:] = True
    r = Region((50, 50, 550, 350), mask, True, size=100, kind="onomatopee", fr="Blam")
    r.style = typeset.Style((0,) * 3, (255,) * 3, (128,) * 3)
    x1, y1, x2, y2 = bounds((typeset.letter(page, [r]) != page).any(-1))
    assert x2 < 230 and y2 < 200  # sur le gros signe, pas au milieu de la scène


def test_drawing_goes_to_the_model():
    img, r = drawn("BAM", "onomatopee", 120, (220, 20, 20), (0, 0, 0))
    r.style = typeset.read_style(img, r)
    assert not inpaint.fill_flat(img.copy(), r, inpaint.make_hole(r, img.shape))


def test_letter_left_by_the_model_is_found():
    before = np.full((60, 200, 3), 255, np.uint8)
    before[10:50, 10:50] = before[10:50, 80:120] = 0  # deux lettres noires
    before[10:50, 150:190] = (200, 80, 40)  # dessin pris à tort dans le masque
    after = before.copy()
    after[10:50, 10:50] = 255  # une seule a été effacée
    r = Region((0, 0, 200, 60), (before != 255).any(-1), True)
    r.style = typeset.Style((0,) * 3, (255,) * 3, (255,) * 3)
    assert bounds(inpaint.leftover(r, before, after)) == (80, 10, 120, 50)
    after[10:50, 80:120] = 255
    assert inpaint.leftover(r, before, after) is None


def test_sfx_around_a_bubble_is_read_alone():
    page, spread = np.full((100, 100, 3), 255, np.uint8), np.zeros((80, 80), bool)
    spread[:10, :10] = spread[70:, 70:] = True
    noise, speech = Region((10, 10, 90, 90), spread, True), Region((45, 45, 55, 55), np.ones((10, 10), bool), False)
    for r in (noise, speech):
        page[r.box[1]:r.box[3], r.box[0]:r.box[2]][r.mask] = 0
    view = np.asarray(ocr.alone(page, noise, [noise, speech]))
    assert (view == 0).all(-1).sum() == spread.sum()  # le bruit entier, sans la réplique qu'il entoure


def test_reading_order():
    boxes = [(10, 10, 90, 90), (110, 10, 190, 90), (10, 110, 190, 190)]
    assert reading_order(boxes, [], rtl=True) == [1, 0, 2]
    assert reading_order(boxes, [], rtl=False) == [0, 1, 2]


def test_pages():
    assert sorted(["p10.png", "p2.png", "p1.png"], key=pages.natural) == ["p1.png", "p2.png", "p10.png"]
    # bande de 6000 px, calme seulement par endroits, coupée n'importe où par le site
    band = np.random.default_rng(1).integers(0, 255, (6000, 400, 3), np.uint8)
    for y in range(600, 6000, 700):
        band[y:y + 60] = 255
    cuts = [Image.fromarray(band[y:y + 750]) for y in range(0, 6000, 750)]
    whole = pages.restitch(cuts)
    assert (np.concatenate(whole) == band).all()
    assert all((np.asarray(p)[-1] == 255).all() for p in whole[:-1])
    striped = Image.fromarray(np.repeat(band[:1], 600, axis=0))  # dessin qui se poursuit d'une image à l'autre
    assert pages.is_webtoon([striped] * 5)
    assert not pages.is_webtoon([Image.new("RGB", (400, 600), "white")] * 5)  # simples marges de pages de manga


def test_next_chapter_is_not_swallowed():
    assert not scraper.left_chapter("https://x.fr/s/chapitre-12", "https://x.fr/s/chapitre-12/2#haut")
    assert not scraper.left_chapter("https://x.fr/s/12/1", "https://x.fr/s/12/2")
    assert scraper.left_chapter("https://x.fr/s/chapitre-12", "https://x.fr/s/chapitre-13")


def run_chapter(count, ask):
    """Passe `count` planches dans toute la chaîne ; `ask` répond à la place de Claude, et la troisième est illisible."""
    img, _, r = bubble()
    png, numbers = io.BytesIO(), itertools.count()
    Image.fromarray(img).save(png, "PNG")

    def reader(img, regions):
        if (n := next(numbers)) == 2:
            raise ValueError("illisible")
        regions[0].text = f"texte {n}"

    models = lambda img: ([replace(r, fr="")], []), reader, lambda img, regions: img
    job = pipeline.Job("clé", "", [(f"{n}.png", png.getvalue()) for n in range(count)], "manga")
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(pipeline, "DATA", Path(folder)), \
            mock.patch.object(pipeline, "models", lambda: models), mock.patch.object(translate.Translator, "ask", ask):
        pipeline.run(job)
    return job


def test_chapter_is_studied_then_eight_pages_go_together():
    together, asked = threading.Barrier(8), {}

    def ask(self, system, content, shape):
        text = content[-1]["text"]
        if shape is translate.Sheet:
            assert len(content) == 3 and "Planche 10\ntexte 9" in text  # dix vignettes en deux images, et tous les textes
            return shape(fiche="Hana tutoie Ren")
        n = int(re.match(r"Planche (\d+)", text)[1]) - 1
        asked[n] = text
        assert "Hana tutoie Ren" in system
        if len(asked) <= 8:
            together.wait(5)  # échoue si moins de huit planches partent ensemble
        if n == 9:
            raise translate.TranslationError("refus")
        return shape(lines=[translate.Line(id=1, scene="Hana → Ren", kind="cri", fr="Réplique")])

    job = run_chapter(10, ask)
    assert [p["error"] for p in job.pages] == ["", "", "ValueError : illisible", *[""] * 6, "refus"]
    assert all(p["ready"] for p in job.pages) and job.done == 10
    assert "<planches_precedentes>\ntexte 3\ntexte 4\ntexte 5\n<" in asked[6] and "<planche_suivante>\ntexte 7\n<" in asked[6]
    assert "[Hana → Ren] Réplique" in asked[9]


def test_account_error_stops_the_chapter():
    asked = []

    def ask(self, system, content, shape):
        asked.append(shape)
        time.sleep(0.05)
        raise translate.TranslationError("sans fiche") if shape is translate.Sheet else translate.AccountError("limite")

    try:
        run_chapter(60, ask)
    except translate.AccountError:
        assert asked[0] is translate.Sheet and 1 < len(asked) < 30  # les planches restantes ne sont pas envoyées
    else:
        raise AssertionError("chapitre poursuivi sans compte")


FAKE_CLAUDE = """
import json, sys
image, text = json.loads(sys.stdin.readline())["message"]["content"]
say = lambda **event: print(json.dumps(event), flush=True)
say(type="system", subtype="api_retry", usage_limit={"resets_at": 1234})
if "non" in text["text"]:
    say(type="result", is_error=True, api_error_status=429, result="You've hit your weekly limit")
else:
    say(type="result", structured_output={"lines": [{"id": 1, "scene": "A → B", "kind": "cri", "fr": "Arrête !"}]})
"""


def test_without_key_the_subscription_translates():
    img, pauses, setpriv = Image.new("RGB", (60, 60)), [], shutil.which("setpriv")
    with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, PATH=folder):
        assert not translate.connected()  # Claude Code absent
        Path(folder, "claude").write_text(f"#!{sys.executable}{FAKE_CLAUDE}")
        Path(folder, "claude").chmod(0o755)
        Path(folder, "setpriv").symlink_to(setpriv)
        good, bad = (Region((5, 5, 40, 40), None, False, text=text) for text in ("やめろ", "non"))
        translator = translate.Translator("", pauses.append, [[good], [], [], [], [bad]])
        translator(0, img, [good])
        assert (good.kind, good.fr, pauses[0], pauses[-1]) == ("cri", "Arrête !", 1234, 0)
        translator.waiting["autre appel"] = 99
        translator.wait(0)
        assert pauses[-1] == 99  # l'heure de reprise reste affichée tant qu'un appel attend
        try:
            translator(4, img, [bad])
        except translate.AccountError as error:
            assert pipeline.hopeless(error) and "weekly limit" in pipeline.explain(error)
        else:
            raise AssertionError("limite de la semaine ignorée")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
