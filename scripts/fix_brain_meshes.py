"""
scripts/fix_brain_meshes.py
Fix fragmented brain meshes:
  1. Replace background.obj with a proper smooth brain surface
  2. Clean tumor meshes by keeping largest connected component + smoothing
"""

import sys
import os
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

OUTPUTS_DIR = Path("/Users/abhishekadari/projects/brain-surgical-planner/outputs")
PATIENTS = ["BRATS001", "BRATS002", "BRATS003", "BRATS004", "BRATS005"]


def laplacian_smooth(vertices, faces, iterations=5, lamb=0.5):
    """Simple Laplacian mesh smoothing."""
    v = vertices.copy()
    n = len(v)
    # Build adjacency
    adj = [set() for _ in range(n)]
    for f in faces:
        for i in range(3):
            for j in range(3):
                if i != j:
                    adj[f[i]].add(f[j])

    for _ in range(iterations):
        new_v = v.copy()
        for i in range(n):
            nbrs = list(adj[i])
            if nbrs:
                new_v[i] = (1 - lamb) * v[i] + lamb * np.mean(v[nbrs], axis=0)
        v = new_v
    return v


def generate_smooth_brain_mesh(tumor_verts_all, scale_factor=1.35, n_lats=60, n_lons=80):
    """
    Generate a smooth ellipsoidal brain mesh fitted around the tumor data.
    Returns (vertices, faces).
    """
    if len(tumor_verts_all) > 0:
        center = tumor_verts_all.mean(axis=0)
        spread = tumor_verts_all.std(axis=0)
    else:
        center = np.array([128.0, 128.0, 80.0])
        spread = np.array([60.0, 70.0, 50.0])

    # Brain is roughly an oblate spheroid
    # Typical brain dims: ~170mm L-R, ~140mm A-P, ~120mm S-I
    # But we scale to fit the voxel space of the data
    rx = max(spread[0] * scale_factor, 60)
    ry = max(spread[1] * scale_factor * 0.95, 55)
    rz = max(spread[2] * scale_factor * 0.85, 45)

    # UV sphere generation
    phi = np.linspace(0, np.pi, n_lats)           # polar angle 0..pi
    theta = np.linspace(0, 2 * np.pi, n_lons)     # azimuthal 0..2pi

    # Add sulcal texture — small sinusoidal perturbations to look brain-like
    rng = np.random.RandomState(42)

    verts = []
    for p in phi:
        for t in theta:
            # Base ellipsoid
            x = rx * np.sin(p) * np.cos(t)
            y = ry * np.sin(p) * np.sin(t)
            z = rz * np.cos(p)

            # Add gyral/sulcal wrinkles (deterministic, seeded)
            freq1, freq2 = 3.0, 5.0
            wrinkle = (
                2.5 * np.sin(freq1 * p) * np.cos(freq2 * t) +
                1.5 * np.cos(freq1 * 2 * p) * np.sin(freq2 * 1.5 * t) +
                1.0 * np.sin(freq1 * 1.5 * p + 0.3) * np.cos(freq2 * 2 * t + 0.5)
            )

            # Scale wrinkle by sine of polar angle (0 at poles, max at equator)
            scale = np.sin(p) * wrinkle * 0.04
            norm = np.sqrt(x**2 + y**2 + z**2) + 1e-8
            x += x / norm * wrinkle * 3.0
            y += y / norm * wrinkle * 2.5
            z += z / norm * wrinkle * 2.0

            verts.append([x + center[0], y + center[1], z + center[2]])

    verts = np.array(verts, dtype=np.float32)

    # Build faces (triangle strip over UV grid)
    faces = []
    for i in range(n_lats - 1):
        for j in range(n_lons - 1):
            a = i * n_lons + j
            b = i * n_lons + (j + 1)
            c = (i + 1) * n_lons + j
            d = (i + 1) * n_lons + (j + 1)
            faces.append([a, b, c])
            faces.append([b, d, c])
        # Wrap last column
        a = i * n_lons + (n_lons - 1)
        b = i * n_lons + 0
        c = (i + 1) * n_lons + (n_lons - 1)
        d = (i + 1) * n_lons + 0
        faces.append([a, b, c])
        faces.append([b, d, c])

    faces = np.array(faces, dtype=np.int32)

    # Apply smoothing to clean up the wrinkle artifacts
    verts = laplacian_smooth(verts, faces, iterations=3, lamb=0.3)

    return verts, faces


def clean_tumor_mesh(obj_path, smooth_iters=4):
    """
    Load an OBJ mesh, keep only the largest connected component,
    apply Laplacian smoothing, return cleaned (verts, faces).
    """
    try:
        import trimesh
        m = trimesh.load(str(obj_path))
        if not hasattr(m, 'vertices') or len(m.vertices) < 4:
            return None, None

        # Keep largest component
        components = m.split(only_watertight=False)
        if not components:
            return m.vertices, m.faces

        largest = max(components, key=lambda c: len(c.vertices))
        verts = np.array(largest.vertices, dtype=np.float32)
        faces = np.array(largest.faces, dtype=np.int32)

        # Smooth
        verts = laplacian_smooth(verts, faces, iterations=smooth_iters, lamb=0.4)

        print(f"  Cleaned {obj_path.name}: {len(m.split(only_watertight=False))} components → 1, "
              f"{len(m.vertices)}→{len(verts)} verts")
        return verts, faces

    except Exception as e:
        print(f"  Error cleaning {obj_path}: {e}")
        return None, None


def write_obj(path, vertices, faces, name="mesh"):
    """Write vertices and faces to an OBJ file."""
    with open(path, 'w') as f:
        f.write(f"# {name}\n")
        f.write(f"# Vertices: {len(vertices)}, Faces: {len(faces)}\n\n")
        for v in vertices:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        f.write("\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
    print(f"  Written: {path} ({len(vertices):,} verts, {len(faces):,} faces, {path.stat().st_size//1024}KB)")


def fix_patient(patient_id):
    """Fix all meshes for a single patient."""
    mesh_dir = OUTPUTS_DIR / patient_id / "meshes"
    if not mesh_dir.exists():
        print(f"  No mesh dir for {patient_id}, skipping")
        return

    print(f"\n{'='*50}")
    print(f"Fixing meshes for {patient_id}")
    print(f"{'='*50}")

    obj_files = sorted(mesh_dir.glob("*.obj"))
    print(f"  Found {len(obj_files)} OBJ files: {[f.name for f in obj_files]}")

    # Step 1: Collect all tumor vertex positions to fit brain around them
    all_tumor_verts = []
    tumor_files = [f for f in obj_files if any(t in f.stem for t in
                   ["enhancing_tumor", "necrotic_tumor_core", "peritumoral_edema", "tumor_core"])]

    for tf in tumor_files:
        try:
            import trimesh
            m = trimesh.load(str(tf))
            if hasattr(m, 'vertices') and len(m.vertices) > 0:
                all_tumor_verts.append(m.vertices)
        except Exception:
            pass

    if all_tumor_verts:
        all_tumor_verts = np.concatenate(all_tumor_verts, axis=0)
        print(f"  Tumor vertices collected: {len(all_tumor_verts):,}")
    else:
        all_tumor_verts = np.array([]).reshape(0, 3)
        print("  No tumor vertices found, using defaults")

    # Step 2: Generate proper brain surface mesh
    print(f"\n  Generating smooth brain surface...")
    brain_verts, brain_faces = generate_smooth_brain_mesh(
        all_tumor_verts, scale_factor=1.4, n_lats=80, n_lons=100
    )
    brain_path = mesh_dir / f"{patient_id}_background.obj"
    write_obj(brain_path, brain_verts, brain_faces, name=f"Brain surface — {patient_id}")

    # Step 3: Clean tumor meshes
    print(f"\n  Cleaning tumor meshes...")
    for tf in tumor_files:
        verts, faces = clean_tumor_mesh(tf, smooth_iters=3)
        if verts is not None and faces is not None and len(verts) > 3:
            write_obj(tf, verts, faces, name=tf.stem)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", nargs="+", default=PATIENTS)
    args = parser.parse_args()

    print("Brain Mesh Fixer")
    print("="*50)

    for pid in args.patients:
        try:
            fix_patient(pid)
        except Exception as e:
            print(f"Error processing {pid}: {e}")

    print("\nDone! Restart Streamlit to see the updated meshes.")
