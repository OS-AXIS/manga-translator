"""Effacement : fond uni -> sa couleur exacte ; dessin -> redessiné par FLUX.2 Klein 4B."""
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import Flux2KleinInpaintPipeline
from PIL import Image
from safetensors.torch import load_file, save_file

from detect import bounds

REPO = "black-forest-labs/FLUX.2-klein-4B"
PROMPT = "Remove text. Keep everything else unchanged."  # mesuré plus fidèle que des consignes détaillées
EMBEDS = Path(__file__).parent / "models" / "consigne.safetensors"  # PROMPT encodé ; à supprimer si on le modifie


def prompt_embeds(device):
    """La consigne ne change jamais : l'encoder une fois évite de garder l'encodeur de texte (8 Go) en mémoire."""
    if not EMBEDS.exists():
        pipe = Flux2KleinInpaintPipeline.from_pretrained(REPO, transformer=None, vae=None, dtype=torch.bfloat16)
        with torch.inference_mode():
            embeds, _ = pipe.to(device).encode_prompt(PROMPT, device=device)
        EMBEDS.parent.mkdir(exist_ok=True)
        save_file({"embeds": embeds.cpu().contiguous()}, EMBEDS)
    return load_file(EMBEDS)["embeds"]


class Eraser:
    def __init__(self, device, dtype):
        self.prompt = prompt_embeds(device).to(device, dtype)
        self.pipe = Flux2KleinInpaintPipeline.from_pretrained(REPO, text_encoder=None, tokenizer=None,
                                                              dtype=dtype).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, img, regions):
        """Page débarrassée du lettrage de `regions`."""
        h, w = img.shape[:2]
        page = np.pad(img, ((0, -h % 16), (0, -w % 16), (0, 0)), mode="edge")
        drawn = [(r, hole) for r in regions if not fill_flat(page, r, hole := make_hole(r, page.shape))]
        before = page.copy()
        self.redraw_all(page, [hole for _, hole in drawn])
        # FLUX voit la planche d'origine : une lettre à demi cachée passe parfois pour du dessin, et reste
        for r, _ in drawn:
            if (part := leftover(r, before, page)) is not None:
                hole, strokes = make_hole(r, page.shape, part), make_hole(r, page.shape, part, grow=2)
                page[strokes] = np.median(page[hole & ~strokes], axis=0)  # couverte d'abord, elle ne peut être reprise
                self.redraw_all(page, [hole])
        return page[:h, :w]

    def redraw_all(self, page, holes):
        """Redessine chaque trou sur place, plusieurs à la fois quand ils tiennent dans un même cadre."""
        boxes = [bounds(hole) for hole in holes]
        while holes:
            x1, y1, x2, y2 = window(boxes[0], page.shape)
            s = np.s_[y1:y2, x1:x2]
            # un lettrage trop près du bord manque de contexte : il est masqué ici, et traité dans son propre cadre
            done = [i == 0 or (b[0] - x1 >= min(48, b[0]) and b[1] - y1 >= min(48, b[1])
                               and x2 - b[2] >= min(48, page.shape[1] - b[2])
                               and y2 - b[3] >= min(48, page.shape[0] - b[3])) for i, b in enumerate(boxes)]
            page[s] = self.redraw(page[s], np.any([m[s] for m in holes], axis=0),
                                  np.any([m[s] for m, d in zip(holes, done) if d], axis=0))
            holes = [m for m, d in zip(holes, done) if not d]
            boxes = [b for b, d in zip(boxes, done) if not d]

    def redraw(self, crop, hole, paste):
        """Fait redessiner `hole`, et n'en garde que `paste` : le reste de la planche n'est jamais touché."""
        h, w = hole.shape
        # le modèle voit des carrés de 16 px : tout carré touché est redessiné, ainsi que ses voisins
        cells = hole.reshape(h // 16, 16, w // 16, 16).any((1, 3)).astype(np.uint8) * 255
        cells = Image.fromarray(cv2.dilate(cells, np.ones((3, 3), np.uint8))).resize((w, h), Image.Resampling.NEAREST)
        # shortcut: diffusers réduit les cadres de plus de 1 Mpx, à découper en tuiles si de très grandes planches bavent
        new = self.pipe(image=Image.fromarray(crop), mask_image=cells, prompt_embeds=self.prompt, strength=1,
                        num_inference_steps=4, guidance_scale=1, output_type="np",
                        generator=torch.Generator().manual_seed(0)).images[0] * 255
        old = crop.astype(np.float32)
        if new.shape != old.shape:
            new = cv2.resize(new, (w, h), interpolation=cv2.INTER_CUBIC)
        if (np.ptp(crop, axis=2) > 12).mean() < 0.001:  # planche en noir et blanc : aucune teinte parasite
            new = np.repeat(cv2.cvtColor(new, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)

        def blur(a):
            return cv2.GaussianBlur(a, (0, 0), 12).reshape(h, w, -1)

        known = (~cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool))[..., None].astype(np.float32)
        new += blur((old - new) * known) / (blur(known) + 1e-3)  # raccord des teintes au bord du trou
        soft = cv2.GaussianBlur(paste.astype(np.float32), (0, 0), 1.5)[..., None]
        return (soft * new + (1 - soft) * old).clip(0, 255).round().astype(np.uint8)


def leftover(r, before, after):
    """Partie de `r.mask` restée intacte, ou None. Ce qui n'a pas la couleur du lettrage est bien du dessin."""
    x1, y1, x2, y2 = r.box
    old, new = before[y1:y2, x1:x2].astype(np.int16), after[y1:y2, x1:x2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(r.mask.astype(np.uint8))

    def share(pixels):
        return np.bincount(labels.ravel(), pixels.ravel(), count) / stats[:, cv2.CC_STAT_AREA]

    # mesuré : au moins 40 % des pixels changent quand une lettre est effacée, 3 % au plus sinon
    kept = (share(np.abs(new - old).max(-1) > 40) < 0.15) & (share(np.linalg.norm(old - r.style.fill, axis=2) < 100) > 0.25)
    kept[0] = False  # 0 : hors des lettres
    part = kept[labels]
    return part if part.sum() > 0.08 * r.mask.sum() else None


def make_hole(r, shape, glyphs=None, grow=None):
    """Glyphes (tous, ou seulement `glyphs`) plus une marge pour leur contour ou leur lueur."""
    grow = grow or max(6, shape[1] // 200, r.style.reach + 3)
    x1, y1, x2, y2 = r.box
    full = np.zeros(shape[:2], np.uint8)
    full[y1:y2, x1:x2] = r.mask if glyphs is None else glyphs
    return cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)) > 0


def fill_flat(page, r, hole):
    """Efface sur place un texte entouré d'un fond uni ; False s'il est posé sur un dessin."""
    if r.area is None:
        around = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~hole
        color = np.median(page[around], axis=0)
        # le moindre trait qui traverse (bord de case, décor) doit être redessiné et non recouvert
        if (np.abs(page[around] - color).max(-1) < 16).mean() < 0.995:
            return False
        page[hole] = color
        return True

    around = bounds(hole)
    x1, y1 = np.minimum(around[:2], r.area_box[:2])
    x2, y2 = np.maximum(around[2:], r.area_box[2:])

    def local(mask, box):
        out = np.zeros((y2 - y1, x2 - x1), np.uint8)
        out[box[1] - y1: box[3] - y1, box[0] - x1: box[2] - x1] = mask
        return out

    crop, hole = page[y1:y2, x1:x2], hole[y1:y2, x1:x2]
    zone, glyphs = local(r.area, r.area_box), local(r.mask, r.box)
    inside = cv2.erode(zone, np.ones((9, 9), np.uint8), borderValue=0) > 0
    blank = inside & (cv2.dilate(glyphs, np.ones((5, 5), np.uint8)) == 0)
    zone, glyphs = zone > 0, glyphs > 0
    if not blank.any():
        return False
    color = np.median(crop[blank], axis=0)
    marks = np.abs(crop - color).max(-1) >= 16
    if marks[blank].mean() > 0.15:
        return False

    # chaque tache qui tranche sur le fond : texte, signe oublié par le détecteur, ou trait de la bulle à préserver
    count, labels, stats, centers = cv2.connectedComponentsWithStats(marks.astype(np.uint8))
    text, edge = np.zeros(count, bool), np.zeros(count, bool)
    text[labels[glyphs]] = True
    edge[labels[zone & ~inside]] = True
    small = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(1) < 1.5 * r.size
    beside = ((centers > np.subtract(r.box[:2], (x1 + r.size, y1 + r.size)))
              & (centers < np.subtract(r.box[2:], (x1 - r.size, y1 - r.size)))).all(1)
    missed, keep = ~text & small & ~edge & beside, ~text & (edge | ~small)
    missed[0] = keep[0] = False  # 0 : le fond lui-même
    spots = cv2.dilate(missed[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # la zone prédite s'arrête parfois au milieu des lettres : au-delà, on efface les taches qui ne sont que du texte
    letters = text & (np.bincount(labels[hole], minlength=count) > 0.9 * stats[:, cv2.CC_STAT_AREA])
    crop[((hole | spots) & zone | hole & letters[labels] | glyphs) & ~keep[labels]] = color
    return True


def window(box, shape):
    """Cadre en multiples de 16 px, avec assez de dessin autour du texte pour que le modèle comprenne la scène."""
    margin = max(128, int(0.35 * max(box[2] - box[0], box[3] - box[1])))
    spans = []
    for lo, hi, size in ((box[0], box[2], shape[1]), (box[1], box[3], shape[0])):
        side = min(size, max(640, (hi - lo + 2 * margin + 15) // 16 * 16))
        start = int(np.clip((lo + hi - side) // 2, 0, size - side))
        spans.append((start, start + side))
    return spans[0][0], spans[1][0], spans[0][1], spans[1][1]
