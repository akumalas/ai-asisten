"""Extract Akeno Himejima 3D FBX model and textures from a Unity .unitypackage archive."""
from __future__ import annotations

import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "model3d"

WANTED = {
    "Assets/AkenoHimejima/AkenoHimejima.fbx": "AkenoHimejima.fbx",
    "Assets/AkenoHimejima/Tex/Dress1.png": "Dress1.png",
    "Assets/AkenoHimejima/Tex/Dress2.png": "Dress2.png",
    "Assets/AkenoHimejima/Tex/Hairs.png": "Hairs.png",
    "Assets/AkenoHimejima/Tex/Head.png": "Head.png",
    "Assets/AkenoHimejima/Tex/Headoutline.png": "Headoutline.png",
}


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python extract_unitypackage.py <path-to.unitypackage>", file=sys.stderr)
        return 1

    pkg_path = Path(sys.argv[1])
    if not pkg_path.exists():
        print(f"ERROR: Not found: {pkg_path}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    extracted = 0

    with tarfile.open(pkg_path, "r:gz") as tf:
        paths: dict[str, str] = {}
        members: dict[str, tarfile.TarInfo] = {}
        for m in tf.getmembers():
            parts = m.name.replace("\\", "/").split("/")
            if len(parts) < 2:
                continue
            guid, fname = parts[0], parts[1]
            if fname == "pathname":
                f = tf.extractfile(m)
                if f:
                    paths[guid] = f.read().decode("utf-8", errors="replace").splitlines()[0].strip()
            elif fname == "asset":
                members[guid] = m

        for guid, unity_path in sorted(paths.items(), key=lambda kv: kv[1]):
            out_name = WANTED.get(unity_path)
            if not out_name or guid not in members:
                continue
            src = tf.extractfile(members[guid])
            if not src:
                continue
            out_file = OUT_DIR / out_name
            data = src.read()
            out_file.write_bytes(data)
            extracted += 1
            print(f"[extracted] {out_name} ({len(data):,} bytes)")

    print(f"Done! Extracted {extracted}/{len(WANTED)} files to {OUT_DIR}")
    return 0 if extracted == len(WANTED) else 2


if __name__ == "__main__":
    raise SystemExit(main())
