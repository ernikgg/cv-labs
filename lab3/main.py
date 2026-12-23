"""ЛР №3. Каскады Хаара: лицо, глаза, улыбка и FPS."""
import argparse
import json
import time
from pathlib import Path

import cv2
from common import draw_text, read_image, save_image


class FaceDetector:
    def __init__(self):
        folder = Path(cv2.data.haarcascades)
        # Загрузка XML из памяти поддерживает пути с кириллицей в Windows.
        def load_cascade(name):
            xml = (folder / name).read_text(encoding="utf-8")
            storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            try:
                cascade = cv2.CascadeClassifier()
                if not storage.isOpened() or not cascade.read(storage.getFirstTopLevelNode()):
                    raise RuntimeError(f"Не удалось загрузить каскад {name}")
                return cascade
            finally:
                storage.release()

        self.face = load_cascade("haarcascade_frontalface_default.xml")
        self.eye = load_cascade("haarcascade_eye_tree_eyeglasses.xml")
        self.smile = load_cascade("haarcascade_smile.xml")
        if any(cascade.empty() for cascade in (self.face, self.eye, self.smile)):
            raise RuntimeError("Не удалось загрузить каскады Хаара OpenCV 4.x.")

    def process(self, frame, fps=0.0):
        result = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face.detectMultiScale(cv2.equalizeHist(gray), scaleFactor=1.1,
                                           minNeighbors=6, minSize=(55, 55))
        messages = [f"FPS: {fps:.1f}"]
        statuses = []
        for x, y, w, h in sorted(faces, key=lambda box: box[2] * box[3], reverse=True):
            x, y, w, h = map(int, (x, y, w, h))
            # Нормализация размера ROI делает параметры каскадов независимыми от размера лица.
            n = 240
            roi = cv2.equalizeHist(cv2.resize(gray[y:y+h, x:x+w], (n, n)))
            cv2.rectangle(result, (x, y), (x+w, y+h), (255, 190, 0), 2)

            def draw_roi_box(box, color, offset=0):
                bx, by, bw, bh = box
                cv2.rectangle(result, (x + round(bx*w/n), y + round((by+offset)*h/n)),
                              (x + round((bx+bw)*w/n), y + round((by+offset+bh)*h/n)), color, 2)

            # Глаза ищем в верхних 60% лица, по одному для каждой половины.
            eyes = self.eye.detectMultiScale(roi[:144], scaleFactor=1.05, minNeighbors=4,
                                              minSize=(20, 20), maxSize=(90, 90))
            chosen = {}
            for ex, ey, ew, eh in eyes:
                cx, cy = ex+ew/2, ey+eh/2
                if not (24 < cx < 216 and 36 < cy < 132):
                    continue
                side = "left" if cx < n/2 else "right"
                if side not in chosen or ew*eh > chosen[side][2]*chosen[side][3]:
                    chosen[side] = (ex, ey, ew, eh)
            for box in chosen.values():
                draw_roi_box(box, (0, 255, 0))

            # Улыбку ищем только в нижней половине лица.
            offset = 120
            smiles = self.smile.detectMultiScale(roi[offset:], scaleFactor=1.2,
                                                 minNeighbors=20, minSize=(45, 20))
            smiling = len(smiles) > 0
            if smiling:
                draw_roi_box(max(smiles, key=lambda box: box[2]*box[3]), (255, 0, 255), offset)
            statuses.append({"eyes": len(chosen), "smiling": smiling})

        if statuses:
            # При нескольких лицах робот обращается к самому крупному.
            primary = statuses[0]
            if not primary["smiling"]:
                messages.append("Улыбнись")
            if primary["eyes"] < 2:
                messages.append("Открой глаза")
        else:
            messages.append("Лицо не обнаружено")
        return draw_text(result, messages), statuses


class FPSCounter:
    def __init__(self):
        self.start = time.time()
        self.previous = None
        self.frames = 0

    def tick(self):
        now = time.time()
        difference = now - self.previous if self.previous is not None else 0
        self.previous = now
        self.frames += 1
        return 1 / difference if difference > 0 else 0.0

    def stats(self):
        duration = max(0.0, time.time() - self.start)
        return {"frames": self.frames, "duration_seconds": duration,
                "average_fps": self.frames / duration if duration > 0 else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", type=Path)
    source.add_argument("--image", nargs="+", type=Path, help="Изображения для отдельной проверки")
    parser.add_argument("--repeat", type=int, default=1, help="Повторы набора фотографий для замера FPS")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("lab3/results"))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    detector = FaceDetector()

    if args.image:
        if args.repeat < 1:
            parser.error("--repeat должно быть положительным")
        images = [(path, read_image(path)) for path in args.image]
        # Одинаковая высота упрощает сравнение производительности.
        images = [(p, cv2.resize(f, (round(f.shape[1]*720/f.shape[0]), 720))) for p, f in images]
        timing = FPSCounter()
        records = []
        for repeat in range(args.repeat):
            for path, frame in images:
                fps = timing.tick()
                result, statuses = detector.process(frame, fps)
                if repeat == args.repeat - 1:
                    save_image(args.output / f"{path.stem}_detection.png", result)
                    records.append({"image": path.name, "faces": statuses})
                    if not args.no_show:
                        cv2.imshow("Face detection", result)
                        cv2.waitKey(0)
        stats = {"source": "image_benchmark", **timing.stats(), "detections": records}
        if not args.no_show:
            cv2.destroyAllWindows()
    else:
        cap = cv2.VideoCapture(str(args.video) if args.video else args.camera)
        if not cap.isOpened():
            raise RuntimeError("Не удалось открыть камеру или видео.")
        timing = FPSCounter()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                fps = timing.tick()
                result, _ = detector.process(frame, fps)
                if not args.no_show:
                    cv2.imshow("Face detection", result)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("s"):
                        save_image(args.output / ("video" if args.video else "camera")
                                   / f"frame_{timing.frames:05d}.png", result)
                if args.max_frames and timing.frames >= args.max_frames:
                    break
        finally:
            cap.release()
            if not args.no_show:
                cv2.destroyAllWindows()
        stats = {"source": "video" if args.video else "camera", **timing.stats()}

    directory = args.output / ("camera" if stats["source"] == "camera" else "")
    directory.mkdir(parents=True, exist_ok=True)
    stats_path = directory / "fps.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f'Кадров: {stats["frames"]}; время: {stats["duration_seconds"]:.2f} с; средний FPS: {stats["average_fps"]:.2f}')
    print(f"Данные: {stats_path}")


if __name__ == "__main__":
    main()
