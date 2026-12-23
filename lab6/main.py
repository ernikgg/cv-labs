"""ЛР №6: сравнение карт Depth Anything V2 Small и ArUco."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from aruco_common import annotate, camera_parameters, detect_markers, estimate_pose
from common import read_image, save_image
from lab6.download_models import CHECKPOINTS, MODELS

ROOT = Path(__file__).resolve().parent
# Порядок задан по измеренным расстояниям: ближний, средний, дальний.
ORDER = [(5, 0.30), (9, 0.50), (7, 0.75)]


def infer(frame, kind, device='cpu'):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    path = CHECKPOINTS / kind
    weights = path / 'model.safetensors'
    if not weights.is_file():
        raise FileNotFoundError(f'Нет весов {weights}. Запустите python -m lab6.download_models')
    model = AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True,
                                                        use_safetensors=True, trust_remote_code=False).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=image, return_tensors='pt').to(device)
    with torch.inference_mode():
        raw = model(**inputs).predicted_depth
        depth = torch.nn.functional.interpolate(raw.unsqueeze(1), size=frame.shape[:2],
                                                mode='bicubic', align_corners=False)[0,0].cpu().numpy()
    depth = depth.astype(np.float32)
    if depth.shape != frame.shape[:2] or not np.isfinite(depth).all():
        raise ValueError(f'Некорректная карта {kind}')
    config = json.loads((path/'config.json').read_text(encoding='utf-8'))
    meta = {'model': MODELS[kind], 'weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
            'device': device, 'depth_estimation_type': config.get('depth_estimation_type', 'relative'),
            'max_depth': config.get('max_depth'), 'torch_version': torch.__version__}
    return depth, meta


def marker_depth(depth, corners):
    """Медиана сырых значений внутри центральных 30% четырёхугольника."""
    corners = np.asarray(corners, dtype=np.float32)
    center = corners.mean(axis=0)
    polygon = np.rint(center + 0.30*(corners-center)).astype(np.int32)
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, polygon, 1)
    values = depth[mask.astype(bool)]
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('Не удалось измерить глубину в центре маркера')
    return float(np.median(values))


def gap_ratio(values):
    a,b,c = values
    denominator = abs(c-b)
    return None if denominator < 1e-8 else float(abs(b-a)/denominator)


def plot_map(depth, rows, kind, out):
    fig, ax = plt.subplots(figsize=(11, 6))
    plot = ax.imshow(depth, cmap='inferno' if kind == 'relative' else 'viridis')
    fig.colorbar(plot, ax=ax, label='Условные единицы' if kind=='relative' else 'Глубина, м', fraction=.038, pad=.025)
    for row in rows:
        x,y = row['center_px']
        ax.scatter(x,y,s=85,facecolors='none',edgecolors='white',linewidths=1.5)
        text = f"{row['number']} (ID {row['marker_id']})"
        ax.annotate(text, (x,y), xytext=(8,-10), textcoords='offset points', color='white',
                    bbox=dict(facecolor='black', alpha=.65, pad=2, edgecolor='none'))
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(out, dpi=145, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def run(image_path, output, poses_only=False, reuse_depth=False, device='cpu'):
    output.mkdir(parents=True, exist_ok=True)
    frame = read_image(image_path)
    matrix, dist = camera_parameters(frame)
    markers = detect_markers(frame, {i for i,_ in ORDER})
    rows = []
    annotated = frame.copy()
    for number, (marker_id, actual) in enumerate(ORDER,1):
        corners, method = markers[marker_id]
        row = estimate_pose(corners, marker_id, matrix, dist)
        row.update(number=number, actual_m=actual, detection=method)
        annotate(annotated,row,matrix,dist)
        rows.append(row)
    save_image(output/'markers.png', annotated)
    (output/'aruco.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    if poses_only:
        print(json.dumps(rows,ensure_ascii=False,indent=2))
        return rows
    metadata = {}
    maps = {}
    for kind in ('relative','metric'):
        file = output/f'{kind}.npy'
        if reuse_depth:
            maps[kind] = np.load(file, allow_pickle=False)
            metadata[kind] = json.loads((output/f'{kind}_model.json').read_text(encoding='utf-8'))
        else:
            print(f'Инференс: {MODELS[kind]}',flush=True)
            maps[kind], metadata[kind] = infer(frame,kind,device)
            np.save(file, maps[kind], allow_pickle=False)
            (output/f'{kind}_model.json').write_text(json.dumps(metadata[kind],indent=2),encoding='utf-8')
        if maps[kind].shape != frame.shape[:2]:
            raise ValueError('Размер карты не совпадает с исходным кадром')
    for row in rows:
        row['relative_raw'] = marker_depth(maps['relative'], row['corners_px'])
        row['metric_depth_m'] = marker_depth(maps['metric'], row['corners_px'])
        row['metric_vs_opencv_error_m'] = abs(row['metric_depth_m']-row['z_m'])
    ratios = {'relative_raw': gap_ratio([r['relative_raw'] for r in rows]),
              'opencv_z': gap_ratio([r['z_m'] for r in rows]),
              'metric_depth': gap_ratio([r['metric_depth_m'] for r in rows]),
              'actual': gap_ratio([r['actual_m'] for r in rows])}
    for kind in maps:
        plot_map(maps[kind],rows,kind,output/f'{kind}_map.png')
    keys=['number','marker_id','side_m','metric_depth_m','z_m','distance_m','actual_m','relative_raw','metric_vs_opencv_error_m']
    with (output/'depth_comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    result={'markers':rows,'ratios':ratios,'models':metadata,
            'sampling':'median of raw map values in central 30% of marker quadrilateral',
            'comparison':'metric axial depth vs OpenCV tvec[2]; relative raw inverse-depth values'}
    (output/'measurements.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'markers':[{k:r[k] for k in keys} for r in rows], 'ratios':ratios},ensure_ascii=False,indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,default=ROOT/'data/three_markers.jpg')
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--poses-only',action='store_true')
    parser.add_argument('--reuse-depth',action='store_true')
    args=parser.parse_args()
    run(args.image,args.output,args.poses_only,args.reuse_depth,args.device)


if __name__ == '__main__':
    main()
