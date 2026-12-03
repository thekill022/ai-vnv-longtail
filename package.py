"""Validate all videos and create the videos-only submission ZIP."""
import argparse
from pathlib import Path
import zipfile
import cv2
from geometry import CAMERAS, W, H
from render import load_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--trajectories', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    load_trajectories(args.trajectories)
    expected = {f'{i:07d}/{c}.mp4' for i in range(400) for c in CAMERAS}
    paths = sorted(args.videos.glob('*/*.mp4'))
    if {p.relative_to(args.videos).as_posix() for p in paths} != expected:
        raise ValueError('Expected exactly 2400 final videos with the official paths')
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    for path in paths:
        cap = cv2.VideoCapture(str(path))
        metadata = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = ''.join(chr((code >> (8*i)) & 255) for i in range(4)).lower()
        decoded = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (H, W):
                    raise ValueError(f'Unexpected frame shape: {path}')
                decoded += 1
        finally:
            cap.release()
        if metadata[0] != 25 or abs(metadata[1]-5) > .001 or metadata[2:] != (W,H) or codec not in ('avc1','h264') or decoded != 25 or path.stat().st_size >= 50_000_000:
            raise ValueError(f'Invalid video: {path}, metadata={metadata}, codec={codec}, decoded={decoded}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.partial')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_STORED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(args.videos).as_posix())
    if temp.stat().st_size >= 3_000_000_000:
        raise ValueError('ZIP exceeds 3 GB')
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != expected:
            raise ValueError('ZIP integrity check failed')
    temp.replace(args.output)
    print('VALID:', len(paths), 'videos;', args.output.stat().st_size, 'bytes')
    print('Upload the trajectory JSONL separately:', args.trajectories)


if __name__ == '__main__':
    main()
