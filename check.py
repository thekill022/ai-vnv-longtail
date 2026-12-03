"""Run geometry and input-validation checks without dataset images or a video encoder."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import cv2
from geometry import CAMERAS, H, W, calibration, headings, maps, world_points, sample_map, render
from render import load_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-readme', type=Path, required=True)
    args = parser.parse_args()
    cameras = {}
    for name, p in calibration(args.calibration_readme).items():
        K = np.asarray(p['K'],float)
        K[:2] /= 4
        cameras[name] = K, np.asarray(p['R'],float), np.asarray(p['t'],float)
    rng = np.random.default_rng(42)
    image = rng.integers(0,256,(H,W,3),dtype=np.uint8)
    yy,xx = np.indices((H,W))
    for name in CAMERAS:
        K,R,t = cameras[name]
        mx,my,_ = maps(K,R,np.zeros(3))
        assert np.max(abs(mx-xx)) < .001 and np.max(abs(my-yy)) < .001
        mx,my,_,_ = sample_map(world_points(cameras[name],np.zeros(3),0.),cameras[name])
        assert np.array_equal(cv2.remap(image,mx,my,cv2.INTER_LINEAR),image)
        rotated = sample_map(world_points(cameras[name],np.zeros(3),.001),cameras[name])[0]
        if name in ('front','rear'):
            assert rotated[H//2,W//2] < mx[H//2,W//2]
    for sign in (0,1,-1):
        trajectory = np.column_stack((sign*np.arange(1,26),np.zeros(25)))
        assert np.allclose(headings(trajectory),0)
    solid = {name:np.full((H,W,3),80,np.uint8) for name in CAMERAS}
    rendered,_,_ = render(solid,cameras,'front',np.zeros(3),0.)
    assert np.all(rendered == 80), 'Blending introduced dark seams'
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'trajectories.jsonl'
        rows = [{'scenario_id':f'{i:07d}','future_trajectory':np.zeros((25,2)).tolist()} for i in range(400)]
        path.write_text('\n'.join(map(json.dumps,rows)))
        assert len(load_trajectories(path)) == 400
        rows[-1]['scenario_id'] = '0000000'
        path.write_text('\n'.join(map(json.dumps,rows)))
        try:
            load_trajectories(path)
        except ValueError:
            pass
        else:
            raise AssertionError('Duplicate scenario IDs accepted')
    print('PASS: six-camera identity, yaw sign, stop/reverse heading, seam blending, and trajectory validation')


if __name__ == '__main__':
    main()
