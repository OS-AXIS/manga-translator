"""Planches : lecture des images, recollage des webtoons, exports ZIP et PDF."""
import io
import re
import zipfile
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps

FORMATS = ("JPEG", "PNG", "WEBP", "AVIF", "GIF", "BMP", "MPO")


def natural(name):
    """Clé de tri : page2 avant page10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def load(data):
    """Octets d'une image -> RGB ; la transparence devient du blanc."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data), formats=FORMATS))
    if img.has_transparency_data:
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img.convert("RGBA"))
    return img.convert("RGB")


def is_webtoon(images):
    """Bande verticale : images très hautes, ou dessin qui se poursuit d'une image à la suivante."""
    if sum(img.height > 2 * img.width for img in images) >= len(images) / 2:
        return True
    joined = 0
    for a, b in zip(images, images[1:]):
        if a.width == b.width:
            last = np.asarray(a.crop((0, a.height - 1, a.width, a.height))).astype(int)
            first = np.asarray(b.crop((0, 0, b.width, 1))).astype(int)
            # deux marges blanches se ressemblent aussi : seul un bord dessiné prouve la continuité
            joined += bool(np.ptp(last) > 40 and np.abs(last - first).mean() < 12)
    return joined >= max(1, len(images) / 5)


def restitch(images):
    """Recolle la bande, puis la recoupe aux endroits calmes : aucune bulle à cheval sur deux images."""
    width = Counter(img.width for img in images).most_common(1)[0][0]
    band = np.concatenate([np.asarray(img if img.width == width else ImageOps.contain(img, (width, 10**6)))
                           for img in images])
    pages, top = [], 0
    while len(band) - top > 2.4 * width:
        low, high = top + int(1.2 * width), top + int(2.2 * width)
        edges = np.abs(np.diff(band[low:high].astype(np.int16), axis=1)).mean((1, 2)).astype(np.float32)
        calm = cv2.dilate(edges[:, None], np.ones((25, 1)))[:, 0]  # il faut 25 rangées calmes de suite
        cut = low + int(np.argmin(calm + np.abs(np.linspace(-0.5, 0.5, len(calm)))))
        pages.append(Image.fromarray(band[top:cut]))
        top = cut
    return pages + [Image.fromarray(band[top:])]


def export(files, target):
    """Rassemble les planches JPEG dans un ZIP ou un PDF, selon l'extension de `target`."""
    if target.suffix == ".zip":
        with zipfile.ZipFile(target, "w") as archive:
            for i, file in enumerate(files, 1):
                archive.write(file, f"{i:03d}.jpg")
    else:
        first, *rest = [Image.open(file) for file in files]
        first.save(target, "PDF", save_all=True, append_images=rest, quality="keep")
