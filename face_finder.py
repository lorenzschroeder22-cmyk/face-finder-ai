import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from insightface.app import FaceAnalysis

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_DLL_DIR_HANDLES = []


def register_nvidia_dll_dirs():
    if not hasattr(os, "add_dll_directory"):
        return
    nvidia_dir = Path(onnxruntime.__file__).resolve().parent.parent / "nvidia"
    if not nvidia_dir.is_dir():
        return
    for bin_dir in nvidia_dir.glob("*/bin"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(bin_dir)))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Durchsucht Bildordner nach einem Referenzgesicht und kopiert Treffer in einen Zielordner."
    )
    parser.add_argument("--source", type=Path, required=True,
                        help="Ordner mit den zu durchsuchenden Bildern")
    parser.add_argument("--target", type=Path, required=True,
                        help="Ordner, in den Treffer kopiert werden")
    parser.add_argument("--reference", type=Path, required=True,
                        help="Referenzbild oder Ordner mit Referenzbildern der gesuchten Person")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Ähnlichkeitsschwellenwert zwischen 0 und 1 (Standard: 0.5)")
    parser.add_argument("--model", default="buffalo_l",
                        help="InsightFace-Modellname (Standard: buffalo_l)")
    parser.add_argument("--cpu", action="store_true",
                        help="CPU statt CUDA verwenden")
    parser.add_argument("--no-recursive", action="store_true",
                        help="Unterordner nicht mit durchsuchen")
    parser.add_argument("--flat", action="store_true",
                        help="Treffer ohne Unterordner-Struktur kopieren (Achtung: gleiche Dateinamen werden überschrieben)")
    return parser.parse_args()


def collect_images(path, recursive):
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTENSIONS else []
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in path.glob(pattern)
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def embed(app, path):
    image = None
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size > 0:
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        image = None
    if image is None:
        print(f"Warnung: {path} konnte nicht gelesen werden.", file=sys.stderr)
        return []
    return [face.normed_embedding for face in app.get(image)]


def build_reference(app, paths):
    embeddings = []
    for path in paths:
        face_embeddings = embed(app, path)
        if not face_embeddings:
            print(f"Warnung: Kein Gesicht in {path} gefunden.", file=sys.stderr)
        embeddings.extend(face_embeddings)
    if not embeddings:
        sys.exit("Fehler: In keinem Referenzbild wurde ein Gesicht gefunden.")
    reference = np.mean(embeddings, axis=0)
    return reference / np.linalg.norm(reference)


def main():
    args = parse_args()

    if not args.source.exists():
        sys.exit(f"Fehler: Quelle {args.source} existiert nicht.")
    if not args.reference.exists():
        sys.exit(f"Fehler: Referenz {args.reference} existiert nicht.")

    if not args.cpu:
        register_nvidia_dll_dirs()
        try:
            onnxruntime.preload_dlls()
        except AttributeError:
            pass
        print(f"Verfügbare Provider: {onnxruntime.get_available_providers()}")

    providers = (["CPUExecutionProvider"] if args.cpu
                 else ["CUDAExecutionProvider", "CPUExecutionProvider"])
    app = FaceAnalysis(name=args.model, providers=providers)
    app.prepare(ctx_id=-1 if args.cpu else 0, det_size=(640, 640))

    reference_paths = collect_images(args.reference, recursive=True)
    if not reference_paths:
        sys.exit("Fehler: Keine Referenzbilder gefunden.")
    reference = build_reference(app, reference_paths)
    print(f"Referenz aus {len(reference_paths)} Bild(er)n erstellt.")

    images = collect_images(args.source, recursive=not args.no_recursive)
    if not images:
        sys.exit("Fehler: Keine Bilder in der Quelle gefunden.")
    print(f"{len(images)} Bilder gefunden. Suche mit Schwellenwert {args.threshold} ...")

    args.target.mkdir(parents=True, exist_ok=True)
    matches = 0
    for path in images:
        face_embeddings = embed(app, path)
        if not face_embeddings:
            continue
        best = max(float(np.dot(reference, embedding)) for embedding in face_embeddings)
        if best >= args.threshold:
            if args.flat or args.source.is_file():
                destination = args.target / path.name
            else:
                destination = args.target / path.relative_to(args.source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            matches += 1
            print(f"Treffer ({best:.3f}): {path} -> {destination}")

    print(f"Fertig. {matches} von {len(images)} Bildern nach {args.target} kopiert.")


if __name__ == "__main__":
    main()
