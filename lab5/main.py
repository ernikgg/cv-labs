"""ЛР №5: определение расстояния с помощью ArUco-маркера."""
import argparse
import csv
import json
from pathlib import Path

from common import read_image, save_image
from aruco_common import camera_parameters, detect_markers, estimate_pose, annotate

ROOT = Path(__file__).resolve().parent
DISTANCES_CM = (20, 30, 40, 50, 60)


def measure(data, output):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for number, distance_cm in enumerate(DISTANCES_CM, 1):
        path = data / f'{distance_cm}cm.jpg'
        frame = read_image(path)
        matrix, dist = camera_parameters(frame)
        corners, method = detect_markers(frame, {9})[9]
        pose = estimate_pose(corners, 9, matrix, dist)
        actual = distance_cm / 100
        pose.update(image_number=number, filename=path.name, actual_m=actual, detection=method,
                    absolute_error_m=abs(pose['distance_m']-actual),
                    relative_error_pct=100*abs(pose['distance_m']-actual)/actual)
        results.append(pose)
        save_image(output / 'annotated' / f'{path.stem}.png', annotate(frame.copy(), pose, matrix, dist))
        print(f"{path.name}: D={pose['distance_m']:.4f} m, Z={pose['z_m']:.4f} m, actual={actual:.2f} m")
    (output/'measurements.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    columns = ('image_number', 'filename', 'marker_id', 'side_m', 'distance_m', 'z_m', 'actual_m',
               'absolute_error_m', 'relative_error_pct', 'reprojection_rms_px', 'detection')
    with (output/'measurements.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    measure(args.data, args.output)


if __name__ == '__main__':
    main()
