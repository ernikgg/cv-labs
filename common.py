from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


def read_image(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Не удалось прочитать изображение: {path}')
    return image


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f'Не удалось сохранить изображение: {path}')
    data.tofile(path)


@lru_cache(maxsize=8)
def get_font(size):
    return ImageFont.truetype(font_manager.findfont('DejaVu Sans'), size)


def draw_text(frame, lines, position=(10, 10), size=24):
    x, y = position
    font = get_font(size)
    width = min(frame.shape[1] - x, int(max(font.getlength(line) for line in lines)) + 12)
    height = min(frame.shape[0] - y, (size + 8) * len(lines) + 8)
    if width <= 0 or height <= 0:
        return frame
    region = frame[y:y+height, x:x+width]
    image = Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        yy = i * (size + 8)
        draw.rectangle((0, yy, min(width, int(font.getlength(line)) + 10), yy+size+5), fill=(22,22,22))
        draw.text((5, yy+1), line, font=font, fill=(255,255,255))
    frame[y:y+height, x:x+width] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return frame
