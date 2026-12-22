"""Lettrage : reprend l'effet d'origine (couleur, dégradé, contour, lueur, taille, inclinaison) dans la forme de la bulle."""
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pyphen
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).parent / "fonts"  # un fichier par ton, remplaçable ; ton sans fichier -> dialogue.ttf
SFX = "onomatopee"
LEADING = 1.12
MIN_SIZE = 9
PLAIN = {"œ": "oe", "Œ": "OE", "’": "'", "«": '"', "»": '"', "–": "-", "—": "-"}  # le reste vient d'Unicode (É -> E)
HYPHEN, OVERFLOW = 0.75, 0.8  # une césure ou un débordement ne valent le coup que si le texte grandit d'autant
_hyphenate = pyphen.Pyphen(lang="fr", left=3, right=3).inserted


@lru_cache(maxsize=1024)
def font(kind, size):
    path = FONTS / f"{kind}.ttf"
    return ImageFont.truetype(str(path if path.exists() else FONTS / "dialogue.ttf"), size)


@lru_cache(maxsize=None)
def drawable(kind, char):
    """Faux si la police n'a pas ce signe : elle dessinerait un rectangle vide, ou rien."""
    glyph = bytes(font(kind, 40).getmask(char))
    return any(glyph) and glyph != bytes(font(kind, 40).getmask("\U000fffff"))


def writable(kind, text):
    """Texte que la police sait écrire : sans « É », elle donne « EVIDEMMENT » et non « VIDEMMENT »."""
    def known(c):
        return c.isspace() or drawable(kind, c.upper())

    plain = "".join(c if known(c) else PLAIN.get(c) or unicodedata.normalize("NFKD", c) for c in text)
    return "".join(c for c in plain if known(c)).strip()


@lru_cache(maxsize=65536)
def measure(kind, size, line):
    return font(kind, size).getlength(line)


def tokens(text, hyphenate):
    """[(fragment en capitales, est_une_suite_de_mot)] ; la ponctuation double reste collée au mot qui précède."""
    text = re.sub(r"\s+([!?:;»])", "\u00a0\\1", re.sub(r"«\s+", "«\u00a0", text.strip()))
    out = []
    for word in re.split(r"[ \n\t]+", text):
        parts = re.split(r"(?<=\w{3}-)(?=\w{3})", word)  # « peut-être » se coupe au trait d'union, pas « est-ce »
        for i, part in enumerate(parts):
            # une majuscule signale souvent un nom propre : on ne le coupe pas
            long = hyphenate and part[0].islower() and len(part) > 6
            pieces = _hyphenate(part, "\0").split("\0") if long else [part]
            out += [(piece.upper(), bool(i or j)) for j, piece in enumerate(pieces)]
    return out


def join(toks):
    return "".join(("" if cont or not i else " ") + t for i, (t, cont) in enumerate(toks))


def break_lines(toks, widths, kind, size):
    """Répartition la plus régulière des fragments sur len(widths) lignes -> (coût, lignes), ou None."""
    n, best = len(toks), {0: (0.0, [])}
    for width in widths:
        nxt = {}
        for start, (cost, lines) in best.items():
            for end in range(start + 1, n + 1):
                line = join(toks[start:end])
                cut = end < n and toks[end][1]
                if cut and all(cont for _, cont in toks[start:end]):
                    continue  # un mot n'est jamais coupé deux fois
                if cut and not line.endswith("-"):
                    line += "-"
                w = measure(kind, size, line)
                if w > width:
                    break
                c = cost + ((width - w) / width) ** 2 + (0.35 if cut else 0)
                if end not in nxt or c < nxt[end][0]:
                    nxt[end] = (c, lines + [line])
        best = nxt
    return best.get(n)


def layout(area, center, text, kind, max_size, hyphenate):
    """Mise en lignes centrée sur `center` -> (taille, lignes, x, haut), ou None si ça ne tient pas dans `area`."""
    h, w = area.shape
    cx, cy = (int(np.clip(c, 0, s - 1)) for c, s in zip(center, (w, h)))
    # demi-largeur libre et symétrique autour de cx, rangée par rangée
    x = np.arange(w)
    left = cx - np.where(~area[:, : cx + 1], x[: cx + 1], -1).max(1)
    right = np.where(~area[:, cx:], x[cx:], w).min(1) - cx
    half = np.where(area[:, cx], np.minimum(left, right) - 1, 0)
    toks = tokens(text, hyphenate)

    @lru_cache(maxsize=None)
    def attempt(size):
        pitch = size * LEADING
        for n in range(1, len(toks) + 1):
            top = cy - n * pitch / 2
            if top < 0 or top + n * pitch > h:
                return None
            widths = [2 * half[int(top + i * pitch): int(top + (i + 1) * pitch) + 1].min() for i in range(n)]
            if min(widths) > 0 and (res := break_lines(toks, widths, kind, size)):
                return res[0] / n, (size, res[1], cx, top)
        return None

    lo, hi, largest = MIN_SIZE, max(MIN_SIZE, max_size), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if attempt(mid):
            largest, lo = mid, mid + 1
        else:
            hi = mid - 1
    if not largest:
        return None
    # un corps à peine plus petit donne souvent un pavé bien plus régulier
    sizes = range(max(MIN_SIZE, int(largest * 0.87)), largest + 1)
    return min(((r[0] + 0.5 * (1 - s / largest), r[1]) for s in sizes if (r := attempt(s))), key=lambda c: c[0])[1]


def fit(area, centers, text, kind, max_size):
    """Meilleure mise en page parmi plusieurs centres, avec césure si elle agrandit nettement le texte."""
    def best(hyphenate, weight):
        found = [layout(area, c, text, kind, max_size, hyphenate) for c in centers]
        # à taille voisine, on reste à la place du texte d'origine (premier centre)
        return max(((r[0] * weight * (1 if i == 0 else 0.93), r) for i, r in enumerate(found) if r),
                   key=lambda c: c[0], default=(0, None))

    plain = best(False, 1)
    return plain if plain[0] >= 0.8 * max_size else max(plain, best(True, HYPHEN), key=lambda c: c[0])


def place(r, page, max_size, spill=False):
    """Où et comment écrire une réplique -> (taille, lignes, centre du pavé, contour). `spill` : peut mordre sur la bulle."""
    kind, stroke = r.kind, r.style.stroke
    if r.area is None:
        (x0, y0), area = free_area(r.box, page, len(r.fr), r.size)
    else:
        (x0, y0), area, stroke = r.area_box[:2], r.area, None
    room = max(2, int(area.shape[1] * 0.07))
    area, x0 = np.pad(area, ((0, 0), (room, room))), x0 - room
    dist = cv2.distanceTransform(np.pad(area, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    inner = dist > min(dist.max() / 2, max(3, 0.05 * min(area.shape), 0.2 * max_size))
    ys, xs = np.nonzero(inner)
    anchor = (r.box[0] + r.box[2]) / 2 - x0, (r.box[1] + r.box[3]) / 2 - y0
    labels = cv2.connectedComponents((dist > 0.85 * dist.max()).astype(np.uint8))[1]
    ridge_y, ridge_x = np.nonzero(labels == labels[np.unravel_index(dist.argmax(), dist.shape)])
    centers = [anchor, (xs.mean(), ys.mean()), (ridge_x.mean(), ridge_y.mean())]
    score, res = fit(inner, centers, r.fr, kind, max_size)
    longest = max(measure(kind, res[0] if res else MIN_SIZE, word) for word, _ in tokens(r.fr, False))
    if spill and longest > 0.8 * inner.sum(1).max():
        # un mot bute sur les bords : comme un lettreur, on mord un peu sur le contour, lettres cernées du fond
        wide = cv2.dilate(area.astype(np.uint8), np.ones((1, 2 * room + 1), np.uint8)) > 0
        over, wider = fit(wide, centers, r.fr, kind, max_size)
        if over * OVERFLOW > score:
            res, stroke = wider, stroke or r.style.around
    if not res:  # texte bien trop long : déborder vaut mieux qu'une bulle vide
        h, w, stroke = 2 * page[0], int(max(1.5 * area.shape[1], longest)) + 4, stroke or r.style.around
        x0, y0 = np.clip(x0 + anchor[0] - w / 2, 0, max(0, page[1] - w)), y0 + anchor[1] - h / 2
        res = fit(np.ones((h, w), bool), [(w / 2, h / 2)], r.fr, kind, MIN_SIZE)[1]
    size, lines, cx, top = res
    return size, lines, (x0 + cx, y0 + top + len(lines) * size * LEADING / 2), stroke


def render(lines, kind, size, style, stroke):
    """Pavé centré, sur calque transparent : lueur, puis contours, puis lettres (unies ou en dégradé)."""
    f, pitch = font(kind, size), size * LEADING
    rim = max(2, round(size * (0.07 if kind == SFX else 0.13))) if stroke else 0
    blur = size * 0.09 if style.glow else 0
    pad = int(rim + 3 * blur + size * 0.3) + 2
    w = int(max(f.getlength(line) for line in lines)) + 2 * pad
    h = int(len(lines) * pitch) + 2 * pad
    cap = -f.getbbox("H", anchor="ls")[1]
    base = [pad + (i + 0.5) * pitch + cap / 2 for i in range(len(lines))]

    def stencil(width):
        mask = Image.new("L", (w, h))
        for y, line in zip(base, lines):
            ImageDraw.Draw(mask).text((w / 2, y), line, font=f, fill=255, anchor="ms", stroke_width=width)
        return mask

    layer = Image.new("RGBA", (w, h), (*(style.glow or stroke or style.fill), 0))
    if style.glow:
        halo = stencil(rim + max(2, round(size * 0.08)))
        if style.soft:
            halo = halo.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: min(255, int(v * 1.4)))
        layer.putalpha(halo)
    if stroke:
        layer.paste((*stroke, 255), (0, 0), stencil(rim))
    letters = Image.new("RGB", (w, h), style.fill)
    if style.gradient is not None:
        for y in base:
            at = np.interp(np.arange(h), np.linspace(y - cap, y, len(style.gradient)), np.arange(len(style.gradient)))
            rows = [np.interp(at, np.arange(len(style.gradient)), style.gradient[:, c]) for c in range(3)]
            top = int(y - cap - size * 0.3)
            band = np.repeat(np.stack(rows, -1).astype(np.uint8)[max(0, top):, None], w, axis=1)
            letters.paste(Image.fromarray(band), (0, max(0, top)))
    layer.paste(letters, (0, 0), stencil(0))
    return layer


def stamp(img, layer, center):
    img.paste(layer, (round(center[0] - layer.width / 2), round(center[1] - layer.height / 2)), layer)


def frame(mask):
    """Rectangle incliné qui contient le lettrage -> (centre, largeur, hauteur, angle), texte jamais à l'envers."""
    pts = cv2.findNonZero(mask.astype(np.uint8))
    center, (w, h), angle = cv2.minAreaRect(pts)
    if w < h:
        w, h, angle = h, w, angle + 90
    if w < h * 1.25:  # presque carré : l'angle du rectangle n'a pas de sens
        x, y, w, h = cv2.boundingRect(pts)
        return (x + w / 2, y + h / 2), w, h, 0
    return center, w, h, (angle + 90) % 180 - 90


def main_part(mask):
    """Signes éparpillés autour d'un personnage : on écrit du côté le plus chargé, pas en travers de la scène."""
    mask = mask.copy()
    for m in (mask, mask.T):  # colonnes, puis rangées
        used = np.flatnonzero(m.any(0))
        gaps = np.diff(used)
        if len(gaps) and gaps.max() > 0.4 * m.shape[1]:
            cut = used[gaps.argmax()] + 1
            m[np.s_[:, cut:] if m[:, :cut].sum() > m[:, cut:].sum() else np.s_[:, :cut]] = False
    return mask


def draw_sfx(img, r):
    """Onomatopée posée dans l'axe de l'originale, à la même échelle."""
    (cx, cy), w, h, angle = frame(main_part(r.mask))
    text = r.fr.upper()
    probe = font(SFX, 200).getbbox(text, stroke_width=14)
    size = max(12, int(200 * min(w / (probe[2] - probe[0]), h * 1.05 / (probe[3] - probe[1]))))
    layer = render([text], SFX, size, r.style, r.style.stroke)
    stamp(img, layer.rotate(-angle, Image.Resampling.BICUBIC, expand=True), (cx + r.box[0], cy + r.box[1]))


def luminance(rgb):
    return float(np.dot(rgb, (0.299, 0.587, 0.114)))


def crisp(rgb):
    """Un quasi-gris devient noir ou blanc franc, comme dans un lettrage pro."""
    return rgb if np.ptp(rgb) >= 40 else np.full(3, 0.0 if luminance(rgb) < 128 else 255.0)


@dataclass
class Style:
    fill: tuple
    stroke: tuple
    around: tuple  # fond immédiat
    glow: tuple | None = None  # second contour, ou lueur s'il s'estompe
    soft: bool = False
    reach: int = 0  # étendue, en pixels, de ce qui entoure les lettres
    gradient: np.ndarray | None = None  # couleurs de haut en bas des lettres


def read_style(img, r):
    """Relève l'effet du lettrage d'origine."""
    unit = max(1, r.size / 80)  # contours et lueurs grandissent avec les lettres
    pad = int(24 * unit)
    x1, y1, x2, y2 = r.box
    mask = np.pad(r.mask, pad).astype(np.uint8)
    crop = np.pad(img[max(0, y1 - pad): y2 + pad, max(0, x1 - pad): x2 + pad],
                  ((max(0, pad - y1), max(0, y2 + pad - img.shape[0])),
                   (max(0, pad - x1), max(0, x2 + pad - img.shape[1])), (0, 0)), mode="edge").astype(np.float32)
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    beyond = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) / unit
    around = np.median(crop[(beyond > 0) & (beyond < 5)], axis=0)

    def farthest(where, color):  # les bords de glyphes sont mélangés au fond : on garde les pixels les plus tranchés
        far = np.linalg.norm(crop - color, axis=2)
        return np.median(crop[where & (far >= np.quantile(far[where], 0.6))], axis=0)

    inside = depth[mask > 0]
    # seules les onomatopées ont des traits assez épais pour distinguer leur cœur de leur contour
    thick = r.kind == SFX and np.quantile(inside, 0.9) >= 4
    core = depth >= max(1, np.quantile(inside, 0.75))
    fill = crisp(np.median(crop[core], axis=0) if thick else farthest(mask > 0, around))
    rim = farthest((mask > 0) & (depth <= max(2, np.quantile(inside, 0.4))), fill)
    outlined = thick and np.linalg.norm(rim - fill) > 110
    stroke = crisp(rim) if outlined else np.full(3, 255.0 if luminance(fill) < 128 else 0.0)
    shades = gradient(crop, core & (np.linalg.norm(crop - rim, axis=2) > 60) if outlined else core, frame(mask))

    # en s'éloignant des lettres : une couleur unie qui s'arrête net est un contour, qui s'estompe est une lueur
    rings = [np.median(crop[(beyond > d) & (beyond <= d + 1)], axis=0) for d in range(1, 22)]
    near, far = np.median(rings[1:4], axis=0), np.median(rings[14:], axis=0)
    glow, soft, reach = None, False, 0
    if np.linalg.norm(near - far) > 60 and np.abs(crop[(beyond > 2) & (beyond < 5)] - near).mean() < 35:
        share = [np.dot(ring - far, near - far) / np.sum((near - far) ** 2) for ring in rings]
        reach = int(unit * next((d for d, part in enumerate(share, 2) if part < 0.2), 22))
        soft = sum(0.2 < part < 0.8 for part in share) > 3
        if soft or outlined:
            glow = near
        elif r.area is None:  # contour que le masque du détecteur n'inclut pas
            stroke = crisp(near)
        else:
            reach = 0  # ce n'est que le bord de la bulle

    def rgb(color):
        return tuple(int(v) for v in color)

    return Style(rgb(fill), rgb(stroke), rgb(around), None if glow is None else rgb(glow), soft, reach,
                 shades if thick else None)


def gradient(crop, core, box):
    """Couleurs du cœur des lettres, de haut en bas dans l'axe du texte ; None si elles sont unies."""
    center, _, h, angle = box
    turn = cv2.getRotationMatrix2D(center, angle, 1)
    size = crop.shape[1], crop.shape[0]
    flat, core = cv2.warpAffine(crop, turn, size), cv2.warpAffine(core.astype(np.uint8), turn, size) > 0
    cuts = np.linspace(max(0, center[1] - h / 2), center[1] + h / 2, 7).astype(int)
    bands = [flat[a:b][core[a:b]] for a, b in zip(cuts, cuts[1:])]
    colors = np.array([np.median(px, axis=0) for px in bands if len(px) > 20])
    # un vrai dégradé varie nettement d'un bout à l'autre, sans être une texture
    steps = np.linalg.norm(np.diff(colors, axis=0), axis=1).sum() if len(colors) > 2 else 0
    ends = np.linalg.norm(colors[-1] - colors[0]) if steps else 0
    return colors if ends > 70 and steps < 1.6 * ends else None


def free_area(box, page, chars, size):
    """Texte posé sur le dessin : rectangle de même centre, élargi si l'original était une colonne étroite."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    need = chars * size * size * 0.9  # surface d'un pavé français de `chars` signes, blancs compris
    w = max(w, 5 * size, min(need / h, 2 * h if h > w else 1.25 * w))
    h = max(h, need / w, 1.3 * size)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, y1 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
    x2, y2 = min(page[1], int(cx + w / 2)), min(page[0], int(cy + h / 2))
    return (x1, y1), np.ones((y2 - y1, x2 - x1), bool)


def letter(clean, regions):
    """Écrit la traduction de chaque région sur `clean`."""
    img, page = Image.fromarray(clean), clean.shape
    for r in regions:
        r.fr = writable(r.kind, r.fr)
    speech = [(r, place(r, page, r.size)) for r in regions if r.fr and r.kind != SFX]
    if speech:
        # corps homogène sur la planche ; seules les répliques déjà plus grosses à l'origine (cris) y échappent
        usual, normal = np.median([p[0] for _, p in speech]), np.median([r.size for r, _ in speech]) * 1.3
        for r, p in speech:
            if p[0] > 1.25 * usual and r.size < normal:
                p = place(r, page, max(MIN_SIZE, int(1.25 * usual)))
            elif p[0] < 0.7 * usual:
                p = place(r, page, int(usual), spill=True)
            size, lines, center, stroke = p
            stamp(img, render(lines, r.kind, size, r.style, stroke), center)
    for r in regions:
        if r.fr and r.kind == SFX:
            draw_sfx(img, r)
    return np.asarray(img)
