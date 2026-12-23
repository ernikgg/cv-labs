import unittest
from pathlib import Path

import cv2
import numpy as np

from aruco_common import camera_parameters, detect_markers, estimate_pose, MARKER_SIZES_M
from common import read_image
from lab6.main import gap_ratio, marker_depth

ROOT = Path(__file__).resolve().parents[1]


class ArucoTests(unittest.TestCase):
    def test_synthetic_pose(self):
        matrix = np.array([[1093.,0,960],[0,1095.,540],[0,0,1]])
        distortion = np.zeros(5)
        h = MARKER_SIZES_M[9]/2
        points = np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]], np.float64)
        tvec = np.array([.02,-.01,.5])
        corners = cv2.projectPoints(points,np.array([3.12,.03,.02]),tvec,matrix,distortion)[0].reshape(4,2)
        pose = estimate_pose(corners,9,matrix,distortion)
        self.assertAlmostEqual(pose['z_m'],.5,places=5)
        self.assertAlmostEqual(pose['distance_m'],np.linalg.norm(tvec),places=5)

    def test_actual_images(self):
        for value in (20,30,40,50,60):
            path = ROOT/f'lab5/data/{value}cm.jpg'
            if not path.exists():
                self.skipTest('Исходные фото доступны только локально')
            frame = read_image(path)
            matrix, distortion = camera_parameters(frame)
            corners,_ = detect_markers(frame,{9})[9]
            self.assertGreater(estimate_pose(corners,9,matrix,distortion)['distance_m'],0)
        frame = read_image(ROOT/'lab6/data/three_markers.jpg')
        self.assertEqual(set(detect_markers(frame,{5,9,7})),{5,9,7})

    def test_depth_sampling_and_ratio(self):
        depth = np.full((100,100),5.,np.float32)
        depth[45:56,45:56] = 2.
        self.assertEqual(marker_depth(depth,[[35,35],[65,35],[65,65],[35,65]]),2.)
        self.assertAlmostEqual(gap_ratio([.3,.5,.75]),.8)
        self.assertIsNone(gap_ratio([1,2,2]))


if __name__ == '__main__':
    unittest.main()
