"""OCR : PaddleOCR-VL 1.8, un seul modèle pour japonais, coréen, chinois et anglais."""
import re

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from detect import glyph_size

REPO = "PaddlePaddle/PaddleOCR-VL-1.8"
BATCH = 16


class Reader:
    def __init__(self, device, dtype):
        self.model = AutoModelForImageTextToText.from_pretrained(REPO, dtype=dtype).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(REPO)
        self.processor.tokenizer.padding_side = "left"

    @torch.inference_mode()
    def __call__(self, img, regions):
        """Remplit `text` et `size` de chaque région."""
        order = sorted(regions, key=lambda r: (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))  # lots homogènes
        for i in range(0, len(order), BATCH):
            batch = order[i:i + BATCH]
            chats = [[{"role": "user", "content": [
                {"type": "image", "image": alone(img, r, regions)},
                {"type": "text", "text": "OCR:"}]}] for r in batch]
            x = self.processor.apply_chat_template(
                chats, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                processor_kwargs={"padding": True}).to(self.model.device, self.model.dtype)
            out = self.model.generate(**x, max_new_tokens=256, do_sample=False)
            texts = self.processor.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, text in zip(batch, texts):
                r.text = re.sub(r"\s+", " ", text).strip()
                r.size = char_size(r.box, r.text, glyph_size(r.mask))


def alone(img, r, regions):
    """Cadre à lire, sans les autres textes qu'il contient : un bruit étalé peut entourer des bulles entières."""
    page, (x1, y1, x2, y2) = img.copy(), r.box
    for other in regions:
        a1, b1, a2, b2 = other.box
        if other is not r and max(x1, a1) < min(x2, a2) and max(y1, b1) < min(y2, b2):
            part = page[b1:b2, a1:a2]
            hide = cv2.dilate(other.mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            part[hide] = 255 if hide.all() else np.median(part[~hide], axis=0)
    page[y1:y2, x1:x2][r.mask] = img[y1:y2, x1:x2][r.mask]
    return Image.fromarray(page).crop((x1 - 4, y1 - 4, x2 + 4, y2 + 4))


def char_size(box, text, glyph):
    """Corps du lettrage d'origine : le plus petit nombre de lignes où tous les signes logent dans la boîte.

    `glyph`, mesuré sur le masque, sert de plafond : exact si les lignes sont espacées, trop grand si elles se touchent.
    """
    text = re.sub(r"<rt>.*?</rt>|<[^>]*>|\s", "", text)  # l'OCR rend les furigana, minuscules, en balises <ruby>
    n = max(1, len(text))
    w, h = box[2] - box[0], box[3] - box[1]
    latin = len(re.findall(r"[A-Za-zÀ-ÿ]", text)) > n / 2
    along, across = (h, w) if h > w and not latin else (w, h)
    lines = 1
    while (size := across / (1.45 * lines - 0.45)) > 8 and lines * along / (size * (0.6 if latin else 1)) < 0.8 * n:
        lines += 1
    return max(8, round(min(size, glyph)))
