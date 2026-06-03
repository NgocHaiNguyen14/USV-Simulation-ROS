#!/usr/bin/env python3
"""
Generates all ocean visual assets for the USV simulation:
  1. Ocean normal map texture (PNG) — encodes wave surface normals
  2. Ocean diffuse texture (PNG)    — deep-water colour with foam
  3. Water mesh OBJ                 — subdivided grid for vertex displacement
"""

import numpy as np
from PIL import Image
import os

OUT_DIR = os.path.join(os.path.dirname(__file__),
                       '../media/materials/textures')
MESH_DIR = os.path.join(os.path.dirname(__file__), '../meshes')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MESH_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────
# 1. Ocean Normal Map  (encodes wave surface normals as RGB)
# ─────────────────────────────────────────────────────────────────
def make_ocean_normal_map(size=512, filename='ocean_normal.png'):
    print(f"  Generating normal map {size}x{size}...")
    x = np.linspace(0, 2*np.pi*6, size)
    y = np.linspace(0, 2*np.pi*6, size)
    X, Y = np.meshgrid(x, y)

    # Superposition of Gerstner-like waves at different directions/freq
    H  = (0.35 * np.sin(X * 1.0 + Y * 0.5)
        + 0.25 * np.sin(X * 0.6 - Y * 1.2 + 1.1)
        + 0.18 * np.sin(X * 2.0 + Y * 0.8 + 2.3)
        + 0.12 * np.sin(X * 0.4 + Y * 2.0 + 0.7)
        + 0.08 * np.sin(X * 3.0 - Y * 0.3 + 3.1)
        + 0.06 * np.sin(X * 1.5 + Y * 1.5 + 1.8))

    # Compute surface normals from height field
    dHdx = np.gradient(H, axis=1)
    dHdy = np.gradient(H, axis=0)

    nx = -dHdx;  ny = -dHdy;  nz = np.ones_like(H)
    length = np.sqrt(nx**2 + ny**2 + nz**2)
    nx /= length;  ny /= length;  nz /= length

    # Pack into RGB [0, 255]:  (n+1)/2 * 255
    r = ((nx + 1) / 2 * 255).astype(np.uint8)
    g = ((ny + 1) / 2 * 255).astype(np.uint8)
    b = ((nz + 1) / 2 * 255).astype(np.uint8)

    img = Image.fromarray(np.stack([r, g, b], axis=2), mode='RGB')
    path = os.path.join(OUT_DIR, filename)
    img.save(path)
    print(f"    Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────
# 2. Ocean Diffuse Texture  (deep water with foam streaks)
# ─────────────────────────────────────────────────────────────────
def make_ocean_diffuse(size=512, filename='ocean_diffuse.png'):
    print(f"  Generating diffuse texture {size}x{size}...")
    x = np.linspace(0, 2*np.pi*4, size)
    y = np.linspace(0, 2*np.pi*4, size)
    X, Y = np.meshgrid(x, y)

    # Base wave pattern for foam crests
    wave = (np.sin(X * 1.2 + Y * 0.4)
          + 0.5 * np.sin(X * 0.5 - Y * 1.8 + 1.2)
          + 0.3 * np.sin(X * 2.5 + Y * 0.8 + 0.6))
    wave = (wave - wave.min()) / (wave.max() - wave.min())

    # Foam: appears at high-wave crests
    foam = np.clip((wave - 0.72) * 6.0, 0.0, 1.0)

    # Deep water base colours  (deep blue → teal)
    h_val = 0.55 - 0.08 * wave   # hue variation
    s_val = 0.80 - 0.10 * wave   # saturation
    v_val = 0.35 + 0.20 * wave   # value

    # Convert HSV → RGB manually
    def hsv2rgb(h, s, v):
        h6 = (h * 6.0) % 6.0
        i  = h6.astype(int)
        f  = h6 - i
        p  = v * (1 - s)
        q  = v * (1 - f * s)
        t  = v * (1 - (1 - f) * s)
        r = np.select([i==0, i==1, i==2, i==3, i==4, i==5], [v, q, p, p, t, v])
        g = np.select([i==0, i==1, i==2, i==3, i==4, i==5], [t, v, v, q, p, p])
        b = np.select([i==0, i==1, i==2, i==3, i==4, i==5], [p, p, t, v, v, q])
        return r, g, b

    r, g, b = hsv2rgb(h_val, s_val, v_val)

    # Add foam (white streaks on crest)
    r = np.clip(r + foam * 0.65, 0, 1)
    g = np.clip(g + foam * 0.70, 0, 1)
    b = np.clip(b + foam * 0.75, 0, 1)

    img_data = np.stack([(r*255).astype(np.uint8),
                          (g*255).astype(np.uint8),
                          (b*255).astype(np.uint8)], axis=2)
    img = Image.fromarray(img_data, mode='RGB')
    path = os.path.join(OUT_DIR, filename)
    img.save(path)
    print(f"    Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────
# 3. Subdivided Water Mesh  (OBJ format, used by Gazebo)
# ─────────────────────────────────────────────────────────────────
def make_water_mesh(size=300, divisions=80, filename='ocean_surface.obj'):
    """
    Flat subdivided grid mesh. The OGRE vertex shader displaces vertices.
    divisions x divisions quads = (2*divisions^2) triangles.
    """
    print(f"  Generating water mesh ({divisions}x{divisions} grid, {size}m)...")
    half = size / 2.0
    step = size / divisions

    verts  = []
    uvs    = []
    faces  = []

    for j in range(divisions + 1):
        for i in range(divisions + 1):
            x = -half + i * step
            y = -half + j * step
            z = 0.0
            verts.append((x, y, z))
            uvs.append((i / divisions * 8.0,   # tile UV 8x for texture detail
                         j / divisions * 8.0))

    def idx(i, j):
        return j * (divisions + 1) + i + 1   # OBJ is 1-indexed

    for j in range(divisions):
        for i in range(divisions):
            a = idx(i,   j  )
            b = idx(i+1, j  )
            c = idx(i+1, j+1)
            d = idx(i,   j+1)
            faces.append((a, b, c))
            faces.append((a, c, d))

    path = os.path.join(MESH_DIR, filename)
    with open(path, 'w') as f:
        f.write("# Ocean surface mesh — generated for USV simulation\n")
        f.write("mtllib ocean_surface.mtl\n\n")
        for (x, y, z) in verts:
            f.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
        f.write("\n")
        for (u, v) in uvs:
            f.write(f"vt {u:.4f} {v:.4f}\n")
        f.write("\nusemtl OceanWater\n")
        for (a, b, c) in faces:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")

    # Write companion MTL
    mtl_path = os.path.join(MESH_DIR, 'ocean_surface.mtl')
    with open(mtl_path, 'w') as f:
        f.write("newmtl OceanWater\n")
        f.write("Ka 0.05 0.15 0.35\n")
        f.write("Kd 0.08 0.28 0.55\n")
        f.write("Ks 0.80 0.85 0.90\n")
        f.write("Ns 180.0\n")
        f.write("map_Kd ../media/materials/textures/ocean_diffuse.png\n")
        f.write("bump ../media/materials/textures/ocean_normal.png\n")

    print(f"    Saved: {path}  ({len(verts)} vertices, {len(faces)} faces)")
    return path


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Generating ocean assets...")
    make_ocean_normal_map(size=512)
    make_ocean_diffuse(size=512)
    make_water_mesh(size=300, divisions=100)
    print("Done.")
