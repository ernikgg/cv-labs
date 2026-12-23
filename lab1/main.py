"""ЛР №1. Применение линейных фильтров для обработки изображений."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import read_image, save_image


def process(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    # Сравнение двух методов повышения резкости.
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened_kernel = cv2.filter2D(image, -1, kernel)
    sharpened_mask = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

    # Градиент Собеля по X и Y; цвет переводится в серый.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edges = cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # Эксперименты с весами и порядком комбинирования.
    sharpened = sharpened_mask
    a = cv2.addWeighted(blurred, 0.5, edges_bgr, 0.5, 0)
    a = cv2.addWeighted(a, 0.5, sharpened, 0.5, 0)
    b = cv2.addWeighted(blurred, 0.35, sharpened, 0.65, 0)
    b = cv2.addWeighted(b, 0.8, edges_bgr, 0.2, 0)
    c = cv2.addWeighted(blurred, 0.2, sharpened, 0.8, 0)
    c = cv2.addWeighted(c, 0.55, edges_bgr, 0.45, 0)
    return {
        "original": image, "blurred": blurred,
        "sharpened_kernel": sharpened_kernel, "sharpened_mask": sharpened_mask,
        "sobel_x": cv2.convertScaleAbs(gx), "sobel_y": cv2.convertScaleAbs(gy),
        "edges": edges, "combined_a": a, "combined_b": b, "combined_c": c,
        "combined": b,
    }


def show_results(results, output, show):
    items = [
        ("original", "Исходное изображение"), ("blurred", "Размытие (5×5)"),
        ("sharpened_kernel", "Резкость: свёртка"),
        ("sharpened_mask", "Резкость: маска нерезкости"),
        ("sobel_x", "Собель по X"), ("sobel_y", "Собель по Y"),
        ("edges", "Величина градиента"), ("combined_a", "Комбинация A"),
        ("combined_b", "Комбинация B (выбрана)"), ("combined_c", "Комбинация C"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    for ax, (key, title) in zip(axes.flat, items):
        image = results[key]
        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("lab1/data/mug.jpg"))
    parser.add_argument("--output", type=Path, default=Path("lab1/results"))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = process(read_image(args.image))
    for name, image in results.items():
        save_image(args.output / f"{name}.png", image)
    show_results(results, args.output, not args.no_show)
    print(f"Результаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
