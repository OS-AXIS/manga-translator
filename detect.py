"""Détection : bulles, textes, onomatopées et cases en un passage (RF-DETR Seg, poids Koharu Layout HighRes)."""
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

REPO = "mayocream/koharu-layout-highres"
TEXT, SFX, BUBBLE, PANEL = range(4)
THRESHOLDS = {TEXT: 0.25, SFX: 0.3, BUBBLE: 0.5, PANEL: 0.4}  # valeurs recommandées par l'auteur du modèle
FAINT = 0.15  # texte incertain (panneau, bruits en petit) : gardé s'il ne recouvre rien de sûr, Claude écarte les erreurs


@dataclass
class Region:
    box: tuple  # x1, y1, x2, y2 des glyphes
    mask: np.ndarray  # glyphes, découpé à `box`
    sfx: bool
    area_box: tuple | None = None  # zone où écrire (intérieur de bulle), si elle existe
    area: np.ndarray | None = None
    text: str = ""
    size: int = 0  # corps du lettrage d'origine, en pixels
    kind: str = ""  # ton choisi par Claude, qui voit la planche : dialogue, cri, pensee, onomatopee…
    fr: str = ""
    style: object = None  # typeset.Style


class Detector:
    def __init__(self, device):
        from rfdetr import RFDETRSeg2XLarge

        self.model = RFDETRSeg2XLarge(num_classes=4, resolution=1920, positional_encoding_size=160,
                                      num_select=160, pretrain_weights=None, device=device)
        state = load_file(hf_hub_download(REPO, "model.safetensors"))
        report = self.model.model.model.load_state_dict(state, strict=False)
        # ce tampon ne sert qu'aux modèles à points-clés ; tout autre écart serait une incompatibilité réelle
        if report.unexpected_keys or set(report.missing_keys) - {"_kp_active_mask"}:
            raise RuntimeError(f"Poids du détecteur incompatibles avec rfdetr : {report}")

    @torch.inference_mode()
    def __call__(self, img):
        """img RGB uint8 -> (régions de texte, cases)."""
        h, w = img.shape[:2]
        found, faint = {c: [] for c in THRESHOLDS}, []
        # le modèle ramène tout à un carré de 1920 px : une bande haute est lue par tranches, pour garder ses lettres nettes.
        # Elles se recouvrent de moitié : ce qui est coupé dans l'une est entier dans l'autre, et merge_duplicates les réunit.
        tall = min(h, int(1.5 * w))
        for top in np.linspace(0, h - tall, ceil((h - tall) / (tall / 2)) + 1).astype(int):
            det = self.model.predict(Image.fromarray(img[top:top + tall]), threshold=FAINT)
            for box, part, cls, conf in zip(det.xyxy, det.mask, det.class_id, det.confidence):
                sure = cls in found and conf >= THRESHOLDS[cls]
                if cls == PANEL and sure:
                    x1, y1, x2, y2 = (int(v) for v in box)
                    found[cls].append((max(0, x1), max(0, y1) + top, min(w, x2), min(tall, y2) + top))
                elif (sure or cls == TEXT) and part.any():
                    mask = np.zeros((h, w), bool)
                    mask[top:top + tall] = part
                    if sure:
                        found[cls].append((mask, float(conf), cls == SFX))
                    else:
                        faint.append((mask, float(conf), True))  # comme un bruit : jamais fusionné à ses voisins
        letters = merge_duplicates(found[TEXT] + found[SFX])
        seen = np.logical_or.reduce([m for m, *_ in letters] + [np.zeros((h, w), bool)])
        halo = cv2.dilate(seen.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        letters += merge_duplicates([(m & ~halo, *rest) for m, *rest in faint if (m & seen).sum() < 0.1 * m.sum()])
        return assemble(img, letters, [m for m, *_ in merge_duplicates(found[BUBBLE])]), found[PANEL]


def bounds(mask):
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def merge_duplicates(letters):
    """Le modèle détecte parfois un lettrage deux fois, ou une onomatopée plus ses morceaux : on les réunit."""
    kept = []
    for mask, conf, sfx in sorted(letters, key=lambda t: -t[0].sum()):
        for k in kept:
            if (k[0] & mask).sum() > 0.6 * mask.sum():
                k[0] |= mask
                if conf > k[1]:
                    k[1:] = [conf, sfx]
                break
        else:
            kept.append([mask.copy(), conf, sfx])
    return kept


def assemble(img, letters, bubbles):
    """Une bulle (ou un lobe de bulles soudées) = une réplique ; le reste est onomatopée ou texte libre."""
    H, W = shape = img.shape[:2]
    owner, regions, loose = np.zeros(shape, np.int32), [], []
    # le contour prédit rogne parfois la bulle : ce liseré lui appartient encore
    edge = np.ones((max(3, W // 50),) * 2, np.uint8)
    near = cv2.dilate(np.logical_or.reduce(bubbles + [owner > 0]).astype(np.uint8), edge) > 0
    ink = np.zeros(shape, bool)
    for mask, _, sfx in letters:
        inside = (mask & near).sum() / mask.sum()
        if inside > 0.6:
            ink |= mask & near
            if inside < 0.85:  # détection à cheval sur une bulle et le texte d'à côté
                loose.append(mask & ~near)
        elif sfx:
            regions.append(Region(bounds(mask), mask, True))
        else:
            loose.append(mask)

    areas = []
    for bubble in bubbles:
        bubble = bubble & (owner == 0)
        if (ink & bubble).any():
            x1, y1, x2, y2 = box = bounds(bubble)
            s = np.s_[y1:y2, x1:x2]
            for lobe in lobes(bubble[s], [(mask & ink)[s] for mask, *_ in letters]):
                areas.append((box, lobe))
                owner[s][lobe] = len(areas)
    if areas:
        _, seed = cv2.distanceTransformWithLabels((owner == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        nearest = np.zeros(seed.max() + 1, np.int32)
        nearest[seed[owner > 0]] = owner[owner > 0]
        for i, (box, lobe) in enumerate(areas, 1):
            glyphs = ink & (nearest[seed] == i)
            if glyphs.sum() > 20:
                regions.append(Region(bounds(glyphs), glyphs, False, box, lobe))

    # textes hors bulle : chacun reçoit la partie de l'aplat qui l'entoure dont il est le plus proche
    texts = merge_fragments(untangle(loose))
    zones, best, closest = [flat_zone(img, m) for m in texts], np.full(shape, np.inf, np.float32), np.zeros(shape, np.int32)
    for i, (mask, zone) in enumerate(zip(texts, zones), 1):
        if zone is not None:
            away = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
            mine = zone & ~near & (away < best)
            best[mine], closest[mine] = away[mine], i
    for i, mask in enumerate(texts, 1):
        region = Region(bounds(mask), mask, False)
        if (zone := closest == i).any():
            x1, y1, x2, y2 = region.area_box = bounds(zone)
            region.area = zone[y1:y2, x1:x2]
        regions.append(region)
    for r in regions:
        x1, y1, x2, y2 = r.box
        r.mask = r.mask[y1:y2, x1:x2].copy()
    return regions


def untangle(masks):
    """Une ligne prise dans deux détections revient à celle dont le reste du texte est le plus proche."""
    masks = [m.copy() for m in masks]
    for i, a in enumerate(masks):
        for b in masks[i + 1:]:
            shared = a & b
            if shared.any():
                rests = [a & ~shared, b & ~shared]
                gaps = [cv2.distanceTransform((~r).astype(np.uint8), cv2.DIST_L2, 5)[shared].mean() if r.any() else 0
                        for r in rests]
                (a if gaps[0] > gaps[1] else b)[shared] = False
    return [m for m in masks if m.sum() > 20]


def lobes(bubble, texts):
    """Bulles soudées : on érode jusqu'à séparer des parties qui ont chacune leur texte, si le col est net."""
    texts = [t & bubble for t in texts if (t & bubble).any()]
    ink = np.logical_or.reduce(texts)
    dist = cv2.distanceTransform(np.pad(bubble, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    for radius in np.linspace(0.05, 0.95, 19) * dist.max():
        count, labels = cv2.connectedComponents((dist > radius).astype(np.uint8))
        neck = {k: radius / dist[labels == k].max() for k in range(1, count)}  # col rapporté à la largeur du lobe
        parts = [k for k in neck if neck[k] < 0.95]
        while len(parts) > 1:
            away = [cv2.distanceTransform((labels != k).astype(np.uint8), cv2.DIST_L2, 5) for k in parts]
            split = [bubble & (np.argmin(away, axis=0) == i) for i in range(len(parts))]
            shares = [(ink & part).sum() / ink.sum() for part in split]
            if min(shares) > 0.1:
                # deux bulles : aucun bloc de texte à cheval sur le col, ou un col étroit et un vrai blanc entre les textes
                apart = all(max((t & part).sum() for part in split) > 0.9 * t.sum() for t in texts)
                if apart or all(neck[k] < 0.85 for k in parts) and gap([ink & p for p in split]) > 0.6 * glyph_size(ink):
                    return [lobe for part in split for lobe in lobes(part, texts)]
                break
            parts.pop(int(np.argmin(shares)))
    return [bubble]


def gap(masks):
    """Plus petite distance entre deux de ces masques, en pixels."""
    return min(cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)[b].min()
               for i, a in enumerate(masks) for b in masks[i + 1:])


def glyph_size(mask):
    """Taille d'un caractère, en pixels : épaisseur typique des rangées (texte horizontal) ou colonnes d'encre."""
    def thickness(filled):
        edges = np.flatnonzero(np.diff(np.pad(filled.astype(np.int8), 1)))
        runs = np.sort(edges[1::2] - edges[::2])
        return float(runs[np.searchsorted(np.cumsum(runs), runs.sum() / 2)])  # médiane pondérée : ignore les points
    return min(thickness(mask.any(1)), thickness(mask.any(0)))


def merge_fragments(masks):
    """Réunit les lignes ou colonnes d'une même réplique détectées séparément."""
    masks = list(masks)
    for i in range(len(masks)):
        j = i + 1
        while j < len(masks):
            a, b = bounds(masks[i]), bounds(masks[j])
            # plafonné : au-delà, ce sont de grands lettrages voisins et non les lignes d'un même texte
            size = min(glyph_size(masks[i]), glyph_size(masks[j]), masks[i].shape[1] / 25)
            for p, q in ((0, 1), (1, 0)):  # p : axe d'alignement, q : axe d'empilement
                overlap = min(a[p + 2], b[p + 2]) - max(a[p], b[p])
                gap = max(a[q], b[q]) - min(a[q + 2], b[q + 2])
                if overlap > 0.5 * min(a[p + 2] - a[p], b[p + 2] - b[p]) and gap < 0.8 * size:
                    masks[i] = masks[i] | masks.pop(j)
                    j = i  # la boîte a grandi : on revoit les précédents
                    break
            j += 1
    return masks


def flat_zone(img, mask):
    """Bulle sans contour ou cartouche non détecté : la zone unie qui entoure le texte, s'il y en a une."""
    H, W = mask.shape
    bx1, by1, bx2, by2 = bounds(mask)
    mx, my = int((bx2 - bx1) * 0.6) + 8, int((by2 - by1) * 0.6) + 8
    s = np.s_[max(0, by1 - my): min(H, by2 + my), max(0, bx1 - mx): min(W, bx2 + mx)]
    crop, glyphs = img[s].astype(np.int16), cv2.dilate(mask[s].astype(np.uint8), np.ones((7, 7), np.uint8))
    ring = cv2.dilate(glyphs, np.ones((9, 9), np.uint8)).astype(bool) & ~glyphs.astype(bool)
    if not ring.any():
        return None
    close = np.abs(crop - np.median(crop[ring], axis=0)).max(-1) < 20
    if close[ring].mean() < 0.9:
        return None  # texte posé sur le dessin
    _, labels = cv2.connectedComponents((close | glyphs.astype(bool)).astype(np.uint8), connectivity=4)
    zone = labels == np.bincount(labels[glyphs.astype(bool)]).argmax()
    full = np.zeros_like(mask)
    full[s] = cv2.morphologyEx(zone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return full


def xy_cut(boxes, rtl):
    """Découpe récursive : bandes de haut en bas, puis colonnes (droite à gauche en manga)."""
    def cut(ids):
        for axis in (1, 0):
            order = sorted(ids, key=lambda i: boxes[i][axis])
            groups, end = [[order[0]]], boxes[order[0]][axis + 2]
            for i in order[1:]:
                size = boxes[i][axis + 2] - boxes[i][axis]
                if boxes[i][axis] >= end - 0.12 * size:
                    groups.append([])
                groups[-1].append(i)
                end = max(end, boxes[i][axis + 2])
            if len(groups) > 1:
                if axis == 0 and rtl:
                    groups.reverse()
                return [i for g in groups for i in cut(g)]
        # imbriquées : la plus proche du coin de départ d'abord
        x0 = max(boxes[i][2] for i in ids) if rtl else min(boxes[i][0] for i in ids)
        y0 = min(boxes[i][1] for i in ids)
        return sorted(ids, key=lambda i: np.hypot((boxes[i][0] + boxes[i][2]) / 2 - x0,
                                                  (boxes[i][1] + boxes[i][3]) / 2 - y0))
    return cut(list(range(len(boxes)))) if boxes else []


def reading_order(boxes, panels, rtl):
    """Case par case, puis texte par texte ; un texte hors case compte comme une case à lui seul."""
    units, members = list(panels), [[] for _ in panels]
    for i, b in enumerate(boxes):
        overlaps = [max(0, min(b[2], p[2]) - max(b[0], p[0])) * max(0, min(b[3], p[3]) - max(b[1], p[1]))
                    for p in panels]
        if overlaps and max(overlaps) > 0:
            members[int(np.argmax(overlaps))].append(i)
        else:
            units.append(b)
            members.append([i])
    return [ids[k] for u in xy_cut(units, rtl) if (ids := members[u]) for k in xy_cut([boxes[i] for i in ids], rtl)]
