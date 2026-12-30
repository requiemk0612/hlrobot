"""Optional rebuild of the low-poly display meshes. Run python -m hl.meshes first."""

import fast_simplification
import numpy as np

from hl.meshes import CACHE, DIR


def simplify(src, dest):
    record = np.dtype([("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.fromfile(src, dtype=record, offset=84)
    v, f = np.unique(data["xyz"].reshape(-1, 3), axis=0, return_inverse=True)
    limit = min(len(data), max(380, min(3000, len(data) // 9)))
    xyz, faces = fast_simplification.simplify(
        v, f.reshape(-1, 3).astype("i4"), target_count=limit
    )
    out = np.zeros(len(faces), dtype=record)
    out["xyz"] = xyz[faces]
    a, b, c = out["xyz"].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    out["normal"] = normals / np.maximum(
        1e-15, np.linalg.norm(normals, axis=1, keepdims=True)
    )
    with dest.open("wb") as stream:
        stream.write(b"Unitree G1. Decimated for display. See ../LICENSE".ljust(80))
        stream.write(len(faces).to_bytes(4, "little"))
        out.tofile(stream)


if __name__ == "__main__":
    target = DIR / "assets/g1/display"
    target.mkdir(exist_ok=True)
    for mesh in sorted(CACHE.glob("*.STL")):
        simplify(mesh, target / mesh.name)
