"""ЛР №2. Детекция мяча и других цветных объектов в HSV."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
from common import draw_text, read_image, save_image


@dataclass
class ColorRange:
    hue: int
    tolerance: int = 9
    min_saturation: int = 100
    min_value: int = 65

    def mask(self, hsv):
        # Hue в OpenCV находится в [0, 179], красный диапазон зациклен.
        low, high = self.hue - self.tolerance, self.hue + self.tolerance
        s, v = self.min_saturation, self.min_value
        if low < 0:
            a = cv2.inRange(hsv, (0, s, v), (high, 255, 255))
            b = cv2.inRange(hsv, (180 + low, s, v), (179, 255, 255))
            return cv2.bitwise_or(a, b)
        if high > 179:
            a = cv2.inRange(hsv, (low, s, v), (179, 255, 255))
            b = cv2.inRange(hsv, (0, s, v), (high - 180, 255, 255))
            return cv2.bitwise_or(a, b)
        return cv2.inRange(hsv, (low, s, v), (high, 255, 255))


PRESETS = {"red": 0, "orange": 15, "yellow": 29, "green": 60, "blue": 115}


def detect(frame, color, min_area=300, ball=False):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = color.mask(hsv)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter else 0
        # У мяча округлый контур; при частичной окклюзии он может быть неполным.
        if ball and circularity < 0.18:
            continue
        score = area * circularity if ball else area
        candidates.append((score, contour))
    if not candidates:
        return mask, None, None
    contour = max(candidates, key=lambda item: item[0])[1]
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return mask, None, None
    center = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))
    return mask, contour, center


def annotate(frame, contour, center):
    result = frame.copy()
    if center is None:
        return draw_text(result, ["Объект не обнаружен"])
    cv2.drawContours(result, [contour], -1, (0, 255, 0), 3)
    cv2.circle(result, center, 5, (255, 255, 255), -1)
    cv2.circle(result, center, 7, (0, 0, 0), 2)
    return draw_text(result, [f"Центр масс: X={center[0]}, Y={center[1]}"])


def process(frame, color, min_area, ball=False):
    mask, contour, center = detect(frame, color, min_area, ball)
    return annotate(frame, contour, center), mask, center


def demo_lighting(image, color, output, min_area):
    """Воспроизводимый опыт с яркостью фото, не съёмка с камеры."""
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, factor in [("normal", 1.0), ("dim", 0.50), ("dark", 0.18)]:
        frame = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        result, mask, center = process(frame, color, min_area)
        save_image(output / f"{name}_input.png", frame)
        save_image(output / f"{name}_detection.png", result)
        save_image(output / f"{name}_mask.png", mask)
        records.append({"condition": name, "factor": factor, "center": center})
        print(f"{name}: {center}")
    (output / "lighting.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="Путь к catball.mp4 или другому видео")
    source.add_argument("--camera", type=int, help="Номер камеры, например 0")
    source.add_argument("--image", type=Path, help="Одиночное изображение")
    parser.add_argument("--color", choices=PRESETS, default="yellow")
    parser.add_argument("--hue", type=int, metavar="0..179")
    parser.add_argument("--tolerance", type=int, default=9)
    parser.add_argument("--min-saturation", type=int, default=100)
    parser.add_argument("--min-value", type=int, default=65)
    parser.add_argument("--min-area", type=float, default=300)
    parser.add_argument("--ball", action="store_true")
    parser.add_argument("--lighting-demo", action="store_true", help="Опыт с яркостью для --image")
    parser.add_argument("--no-show", action="store_true", help="Обработка без окна")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("lab2/results"))
    args = parser.parse_args()
    hue = PRESETS[args.color] if args.hue is None else args.hue
    if not 0 <= hue <= 179 or not 0 <= args.tolerance <= 89 or not 0 <= args.min_saturation <= 255 or not 0 <= args.min_value <= 255:
        parser.error("Некорректные границы HSV")
    color = ColorRange(hue, args.tolerance, args.min_saturation, args.min_value)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.image:
        image = read_image(args.image)
        if args.lighting_demo:
            demo_lighting(image, color, args.output, args.min_area)
        else:
            result, mask, center = process(image, color, args.min_area, args.ball)
            save_image(args.output / "image_detection.png", result)
            save_image(args.output / "image_mask.png", mask)
            print(f"Центр: {center}")
            if not args.no_show:
                cv2.imshow("Detection", result)
                cv2.imshow("Mask", mask)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        return
    if args.lighting_demo:
        parser.error("--lighting-demo требует --image")

    video = args.video or (None if args.camera is not None else Path("lab2/data/catball.mp4"))
    ball = args.ball or (video is not None and video.name.lower() == "catball.mp4")
    if video is not None and not video.is_file():
        parser.error(f"Видеофайл отсутствует: {video}")
    cap = cv2.VideoCapture(str(video) if video is not None else args.camera)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть выбранный источник кадров.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    state = {"frame": None}
    output = args.output / ("camera" if video is None else "video")
    output.mkdir(parents=True, exist_ok=True)
    if not args.no_show:
        cv2.namedWindow("Color detection", cv2.WINDOW_AUTOSIZE)

        # Клик по объекту подбирает его цвет прямо по кадру.
        def pick_color(event, x, y, flags, userdata):
            if event == cv2.EVENT_LBUTTONDOWN and state["frame"] is not None:
                hsv = cv2.cvtColor(state["frame"], cv2.COLOR_BGR2HSV)
                if 0 <= x < hsv.shape[1] and 0 <= y < hsv.shape[0]:
                    h, s, v = map(int, hsv[y, x])
                    color.hue = h
                    color.min_saturation = max(30, s - 70)
                    color.min_value = max(25, v - 90)
                    print(f"HSV: H={h}, S={s}, V={v}")
        cv2.setMouseCallback("Color detection", pick_color)

    frames = hits = 0
    writer = None
    saved_examples = set()
    centers = []
    try:
        while True:
            started = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            state["frame"] = frame
            result, mask, center = process(frame, color, args.min_area, ball)
            frames += 1
            hits += center is not None
            if video is not None:
                centers.append({"frame": frames, "center": center})
            if args.save_video:
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output / "processed.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("Не удалось создать выходное видео.")
                writer.write(result)
            if args.no_show and video is not None:
                name = "first_detected" if center is not None else "first_missing"
                if name not in saved_examples:
                    save_image(output / f"{name}.png", result)
                    save_image(output / f"{name}_mask.png", mask)
                    saved_examples.add(name)
                if (frames - 1) % max(1, round(5 * fps)) == 0:
                    save_image(output / f"frame_{frames:05d}.png", result)
            if not args.no_show:
                cv2.imshow("Color detection", result)
                cv2.imshow("Mask", mask)
                delay = max(1, int(1000 * (1 / fps - (time.perf_counter() - started)))) if video else 1
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    save_image(output / f"frame_{frames:05d}.png", result)
                    save_image(output / f"mask_{frames:05d}.png", mask)
            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()
    stats = {"source": "video" if video is not None else "camera", "frames": frames,
             "detected_frames": hits, "missing_frames": frames - hits}
    if centers:
        stats["centers"] = centers
    (output / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Кадров: {frames}; объект обнаружен: {hits}; кадров без объекта: {frames - hits}")


if __name__ == "__main__":
    main()
