"""Portable rendering core adapted from the v1/v2 submission scripts."""
from pathlib import Path
import ast
import re
import numpy as np
import cv2

CAMERAS = ('front', 'front_left', 'front_right', 'rear', 'rear_left', 'rear_right')
W, H = 876, 568

def calibration(readme):
    text = Path(readme).read_text(encoding='utf-8-sig')
    block = next(b for b in re.findall(r'```python\s*\n(.*?)```', text, re.S) if 'camera_parameters = {' in b)
    assignment = next(n for n in ast.parse(block).body if isinstance(n, ast.Assign))
    class Arrays(ast.NodeTransformer):
        def visit_Call(self, node):
            assert isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
            assert node.func.value.id == 'np' and node.func.attr == 'array' and len(node.args) == 1
            return self.visit(node.args[0])
    return ast.literal_eval(Arrays().visit(assignment.value))

def maps(K, R, displacement):
    y, x = np.indices((H, W), dtype=np.float32)
    rays = np.stack((x, y, np.ones_like(x)), -1) @ np.linalg.inv(K).T @ R
    # shortcut: assumed flat road 1.6 m below camera and distant background; use metric depth when validated.
    ground = rays[..., 2] < -.02
    distance = np.full((H, W), 1000., np.float32)
    distance[ground] = np.minimum(-1.6 / rays[..., 2][ground], 1000)
    world = rays * distance[..., None] + displacement
    camera = world @ R.T
    projected = camera @ K.T
    valid = camera[..., 2] > .1
    mx = (projected[..., 0] / np.maximum(projected[..., 2], .1)).astype(np.float32)
    my = (projected[..., 1] / np.maximum(projected[..., 2], .1)).astype(np.float32)
    inside = valid & (mx >= 0) & (mx < W) & (my >= 0) & (my < H)
    return mx, my, inside

def headings(trajectory):
    velocity=np.diff(np.vstack(([0.,0.],trajectory)),axis=0)
    result=np.zeros(len(velocity))
    for i,v in enumerate(velocity):
        # shortcut: reverse/near-stop motion cannot identify body heading from XY alone; retain heading.
        result[i]=np.arctan2(v[1],v[0]) if np.linalg.norm(v)>=.1 and v[0]>.05 else (result[i-1] if i else 0.)
    return np.unwrap(result)

def world_points(camera, position, yaw):
    K,R,t=camera
    center=-R.T@t
    c,s=np.cos(yaw),np.sin(yaw)
    Q=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    center=Q@center+position
    y,x=np.indices((H,W),dtype=np.float32)
    rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(K).T@R@Q.T
    distance=np.full((H,W),1000.)
    ground=rays[...,2]<-.02
    # shortcut: official visualization uses z=-1.5 m; all non-ground objects remain on this approximate geometry.
    distance[ground]=np.clip((-1.5-center[2])/rays[...,2][ground],.1,1000.)
    return rays*distance[...,None]+center

def sample_map(world, camera):
    K,R,t=camera
    p=world@R.T+t
    uv=p@K.T
    mx=(uv[...,0]/np.maximum(p[...,2],.01)).astype(np.float32)
    my=(uv[...,1]/np.maximum(p[...,2],.01)).astype(np.float32)
    valid=(p[...,2]>.1)&(mx>=0)&(mx<=W-1)&(my>=0)&(my<=H-1)
    confidence=np.minimum.reduce([mx/(W/2),(W-1-mx)/(W/2),my/(H/2),(H-1-my)/(H/2)])
    return mx,my,valid,confidence

def exposure_gains(images,cameras,name):
    world=world_points(cameras[name],np.zeros(3),0.)
    gains={name:np.ones(3)}
    for source in CAMERAS:
        if source==name: continue
        mx,my,valid,confidence=sample_map(world,cameras[source])
        pixels=cv2.remap(images[source],mx,my,cv2.INTER_LINEAR)
        target=images[name]
        mask=valid & (confidence>.08) & (target.min(axis=2)>25) & (target.max(axis=2)<230) & (pixels.min(axis=2)>25) & (pixels.max(axis=2)<230)
        # shortcut: fixed overlap gains correct exposure only; view-dependent reflections remain.
        gains[source]=np.clip(np.median(target[mask].astype(float)/pixels[mask],axis=0),.8,1.25) if mask.sum()>500 else np.ones(3)
    return gains

def render(images,cameras,name,position,yaw,gains=None):
    world=world_points(cameras[name],position,yaw)
    mx,my,valid,_=sample_map(world,cameras[name])
    frame=cv2.remap(images[name],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    own=valid.copy();covered=valid.copy();best=np.full((H,W),-1.)
    alternative=np.zeros_like(frame)
    # Preserve original pixels away from an eight-pixel seam band.
    blend=cv2.distanceTransform(np.pad(own.astype(np.uint8),1),cv2.DIST_L2,3)[1:-1,1:-1]
    alpha=np.clip(blend/8.,0,1)
    for source in CAMERAS:
        if source==name: continue
        sx,sy,ok,confidence=sample_map(world,cameras[source])
        use=(alpha<1) & ok & (confidence>best)
        if not use.any(): continue
        pixels=cv2.remap(images[source],sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        if gains is not None:
            pixels=np.clip(pixels.astype(np.float32)*gains[source],0,255).astype(np.uint8)
        alternative[use]=pixels[use];best[use]=confidence[use];covered|=use
    available=best>=0
    weight=np.where(available,alpha,1.)[...,None]
    frame=np.rint(frame*weight+alternative*(1-weight)).astype(np.uint8)
    return frame,float(own.mean()),float(covered.mean())
