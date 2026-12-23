import json
from pathlib import Path
import cv2
import numpy as np

MARKER_SIZES_M = {9: 0.08, 5: 0.04, 7: 0.05}
CALIBRATION = Path(__file__).resolve().parent / 'lab4/results/calibration.json'


def camera_parameters(frame, calibration=CALIBRATION):
    data = json.loads(Path(calibration).read_text(encoding='utf-8'))
    if not data['resolution_confirmed']:
        raise ValueError('Разрешение калибровки не подтверждено')
    if frame.shape[:2] != (data['image_height'], data['image_width']):
        raise ValueError('Размер кадра отличается от исходной калибровки')
    return np.asarray(data['camera_matrix'], dtype=np.float64), np.asarray(data['dist_coeffs'], dtype=np.float64)


def detect_markers(frame, expected_ids):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    found = {}
    for scale, max_window in ((1.0, 23), (0.5, 51), (1.0, 51), (0.75, 101)):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.adaptiveThreshWinSizeMax = max_window
        if scale != 1.0 or max_window != 23:
            params.perspectiveRemovePixelPerCell = 8
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        scaled = gray if scale == 1 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = detector.detectMarkers(scaled)
        if ids is not None:
            for marker_id, points in zip(ids.ravel(), corners):
                marker_id = int(marker_id)
                if marker_id not in expected_ids or marker_id in found:
                    continue
                pts = (points.reshape(4,2) / scale).astype(np.float32)
                if scale != 1:
                    pts = cv2.cornerSubPix(gray, pts.reshape(-1,1,2), (4,4), (-1,-1),
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)).reshape(4,2)
                found[marker_id] = (pts, f'scale={scale}; window={max_window}')
        if set(found) == set(expected_ids):
            break
    missing = set(expected_ids) - set(found)
    if missing:
        raise RuntimeError(f'Не обнаружены маркеры: {sorted(missing)}')
    return found


def estimate_pose(corners, marker_id, matrix, dist):
    side = MARKER_SIZES_M[marker_id]
    h = side / 2
    object_points = np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]], np.float64)
    ok, rvec, tvec = cv2.solvePnP(object_points, np.asarray(corners, np.float64), matrix, dist,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or not np.isfinite(tvec).all() or tvec[2,0] <= 0:
        raise RuntimeError(f'Некорректная поза маркера {marker_id}')
    projected, _ = cv2.projectPoints(object_points,rvec,tvec,matrix,dist)
    rms = np.sqrt(np.mean(np.sum((projected.reshape(4,2)-corners)**2, axis=1)))
    x,y,z = tvec.ravel()
    center = corners.mean(axis=0)
    return {'marker_id':marker_id,'side_m':side,'center_px':center.tolist(),
            'corners_px':corners.tolist(),'x_m':float(x),'y_m':float(y),'z_m':float(z),
            'distance_m':float(np.linalg.norm(tvec)),'reprojection_rms_px':float(rms),
            'rvec':rvec.ravel().tolist(),'tvec':tvec.ravel().tolist()}


def annotate(frame, pose, matrix, dist):
    points = np.asarray(pose['corners_px'], np.float32).reshape(1,4,2)
    cv2.aruco.drawDetectedMarkers(frame,[points],np.array([[pose['marker_id']]],dtype=np.int32))
    cv2.drawFrameAxes(frame,matrix,dist,np.asarray(pose['rvec']),np.asarray(pose['tvec']),pose['side_m']/2)
    x,y = np.rint(points.reshape(4,2).min(axis=0)).astype(int)
    cv2.putText(frame, f"ID {pose['marker_id']} D={pose['distance_m']:.3f}m Z={pose['z_m']:.3f}m",
                (max(0,x),max(25,y-10)),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,255),2,cv2.LINE_AA)
    return frame
