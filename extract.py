"""Extract only the last observed image from each test camera."""
import argparse
from pathlib import Path
import pyarrow.parquet as pq
from geometry import CAMERAS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = pq.ParquetFile(args.parquet, buffer_size=1024*1024, pre_buffer=False)
    columns = ['scenario_id'] + ['frames_camera_' + c for c in CAMERAS]
    seen = set()
    for batch in source.iter_batches(batch_size=1, columns=columns, use_threads=False):
        row = batch.to_pylist()[0]
        sid = row['scenario_id']
        if not isinstance(sid, str) or sid not in {f'{i:07d}' for i in range(400)} or sid in seen:
            raise ValueError(f'Unexpected or duplicate scenario ID: {sid}')
        seen.add(sid)
        folder = args.output / sid
        folder.mkdir(parents=True, exist_ok=True)
        for name in CAMERAS:
            frames = row['frames_camera_' + name]
            if len(frames) != 21:
                raise ValueError(f'Expected 21 observed frames: {sid}/{name}')
            data = frames[-1]['bytes']
            if not data or not data.startswith(b'\xff\xd8'):
                raise ValueError(f'Expected JPEG bytes: {sid}/{name}')
            target = folder / (name + '.jpg')
            if target.exists():
                raise FileExistsError(f'Refusing to overwrite {target}')
            temp = target.with_suffix('.partial')
            temp.write_bytes(data)
            temp.replace(target)
        print(sid, 'extracted', flush=True)
    if len(seen) != 400:
        raise ValueError(f'Expected 400 scenarios; extracted {len(seen)}')


if __name__ == '__main__':
    main()
