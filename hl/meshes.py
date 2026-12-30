"""Optional meshes, only for rendering. Physics uses the bundled MJCF."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

DIR = Path(__file__).resolve().parents[1]
CACHE = DIR / "runs/meshes"
SOURCE = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/cda5236f98383f6fbaa4820c6b18dba892cd087f/unitree_g1/assets/"


def fetch(name):
    target = CACHE / name
    if not target.exists():
        for i in range(4):
            try:
                with urlopen(SOURCE + name, timeout=45) as f:
                    data = f.read()
                if len(data) < 84:
                    raise ValueError(name)
                target.write_bytes(data)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2 + i)
    return target.stat().st_size


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    names = [
        n.get("file") for n in ET.parse(DIR / "assets/g1/g1.xml").findall("asset/mesh")
    ]
    with ThreadPoolExecutor(6) as pool:
        print(len(names), "meshes,", sum(pool.map(fetch, names)), "bytes")
