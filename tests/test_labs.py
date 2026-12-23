import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from common import read_image
from lab1.main import process as filters
from lab2.main import ColorRange, detect
from lab3.main import FPSCounter, FaceDetector


ROOT = Path(__file__).resolve().parents[1]


class Lab1Tests(unittest.TestCase):
    def test_filters(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[25:75, 25:75] = (0, 100, 200)
        results = filters(image)
        self.assertEqual(len(results), 11)
        for key in ("original", "blurred", "sharpened_kernel", "sharpened_mask", "combined"):
            self.assertEqual(results[key].shape, image.shape)
            self.assertEqual(results[key].dtype, np.uint8)
        self.assertFalse(np.array_equal(results["blurred"], image))
        self.assertEqual(results["edges"].shape, image.shape[:2])
        self.assertEqual(results["edges"].dtype, np.uint8)
        self.assertGreater(results["edges"].max(), 0)


class Lab2Tests(unittest.TestCase):
    def test_center_and_absence(self):
        frame = np.zeros((180, 240, 3), np.uint8)
        cv2.circle(frame, (120, 80), 30, (0, 255, 255), -1)
        mask, contour, center = detect(frame, ColorRange(29), ball=True)
        self.assertIsNotNone(contour)
        self.assertEqual(center, (120, 80))
        self.assertEqual(mask.dtype, np.uint8)
        _, contour, center = detect(np.zeros_like(frame), ColorRange(29), ball=True)
        self.assertIsNone(contour)
        self.assertIsNone(center)

    def test_red_hue_wrap(self):
        hsv = np.array([[[1, 200, 200], [178, 200, 200], [90, 200, 200]]], dtype=np.uint8)
        self.assertEqual(ColorRange(0, 10).mask(hsv).tolist(), [[255, 255, 0]])

    def test_video_sample(self):
        path = ROOT / "lab2/data/catball.mp4"
        if not path.exists():
            self.skipTest("Локальная копия catball.mp4 отсутствует")
        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
            self.assertTrue(ok)
            _, _, center = detect(frame, ColorRange(29), ball=True)
            self.assertIsNotNone(center)
            self.assertLess(abs(center[0] - 768), 30)
            self.assertLess(abs(center[1] - 321), 30)
        finally:
            cap.release()


class Lab3Tests(unittest.TestCase):
    def test_fps(self):
        with patch("lab3.main.time.time", side_effect=[100.0, 100.0, 100.05, 100.1]):
            counter = FPSCounter()
            self.assertEqual(counter.tick(), 0)
            self.assertAlmostEqual(counter.tick(), 20)
            self.assertAlmostEqual(counter.stats()["average_fps"], 20)

    def test_face_examples(self):
        detector = FaceDetector()
        cases = {"selfie.jpg": (2, True), "mike-neutral.jpg": (2, False), "mike-closed.jpg": (0, True)}
        for name, (eyes, smile) in cases.items():
            with self.subTest(name=name):
                frame = read_image(ROOT / "lab3/data" / name)
                frame = cv2.resize(frame, (round(frame.shape[1]*720/frame.shape[0]), 720))
                result, statuses = detector.process(frame, 20)
                self.assertEqual(result.shape, frame.shape)
                self.assertTrue(statuses)
                self.assertEqual(statuses[0]["eyes"], eyes)
                if eyes == 2:
                    self.assertEqual(statuses[0]["smiling"], smile)


if __name__ == "__main__":
    unittest.main()
