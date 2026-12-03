"""Render a supplied trajectory file using the recorded v1 or v2 method."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from geometry import CAMERAS, W, H, calibration, maps, headings, exposure_gains, render


def load_trajectories(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    ids = [row['scenario_id'] for row in rows]
    if len(ids) != 400 or set(ids) != {f'{i:07d}' for i in range(400)}:
        raise ValueError('Expected exactly 400 unique scenario IDs: 0000000..0000399')
    result = {}
    for row in rows:
        trajectory = np.asarray(row['future_trajectory'], dtype=float)
        if trajectory.shape != (25, 2) or not np.isfinite(trajectory).all():
            raise ValueError(f"Invalid trajectory: {row['scenario_id']}")
        result[row['scenario_id']] = trajectory
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--trajectories', type=Path, required=True)
    parser.add_argument('--calibration-readme', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=['v1', 'v2'], default='v2')
    parser.add_argument('--scenario', help='Render one scenario; omit to render all 400')
    args = parser.parse_args()
    predictions = load_trajectories(args.trajectories)
    selected = [args.scenario] if args.scenario else sorted(predictions)
    if any(sid not in predictions for sid in selected):
        raise ValueError('Unknown scenario ID')
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / 'method.txt'
    if marker.exists() and marker.read_text().strip() != args.method:
        raise ValueError('Use a separate output directory for each method')
    marker.write_text(args.method + '\n')
    cameras = {}
    for name, p in calibration(args.calibration_readme).items():
        K = np.asarray(p['K'], float)
        K[:2] /= 4
        R, t = np.asarray(p['R'], float), np.asarray(p['t'], float)
        if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,) or not all(np.isfinite(a).all() for a in [K, R, t]):
            raise ValueError(f'Invalid calibration for {name}')
        cameras[name] = K, R, t
    if set(cameras) != set(CAMERAS):
        raise ValueError('Expected calibration for all six cameras')
    for sid in selected:
        images = {}
        for name in CAMERAS:
            image = cv2.imread(str(args.inputs / sid / (name + '.jpg')))
            if image is None or image.shape[:2] != (2272, 3504):
                raise ValueError(f'Expected a 3504x2272 source image: {sid}/{name}')
            images[name] = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
        trajectory = predictions[sid]
        angles = headings(trajectory)
        folder = args.output / sid
        folder.mkdir(exist_ok=True)
        for name in CAMERAS:
            target = folder / (name + '.mp4')
            if target.exists():
                raise FileExistsError(f'Refusing to overwrite {target}; use a new output directory')
            temp = folder / (name + '.partial.mp4')
            gains = exposure_gains(images, cameras, name) if args.method == 'v2' else None
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'avc1'), 5, (W, H))
            if not writer.isOpened():
                raise RuntimeError('H.264 encoder unavailable; use an OpenCV build with avc1 support')
            try:
                for xy, yaw in zip(trajectory, angles):
                    if args.method == 'v2':
                        frame, _, _ = render(images, cameras, name, np.r_[xy, 0.], yaw, gains)
                    else:
                        K, R, _ = cameras[name]
                        mx, my, _ = maps(K, R, np.r_[xy, 0.])
                        frame = cv2.remap(images[name], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    writer.write(frame)
            finally:
                writer.release()
            cap = cv2.VideoCapture(str(temp))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if count != 25:
                raise RuntimeError(f'Incomplete video: {temp}')
            temp.replace(target)
        print(sid, 'six cameras complete', flush=True)


if __name__ == '__main__':
    main()
