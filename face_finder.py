import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from insightface.app import FaceAnalysis

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PROGRESS_INTERVAL_SECONDS = 2.0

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
        description="Search image folders for a reference face and copy matches to a target folder."
    )
    parser.add_argument("--source", type=Path, required=True,
                        help="Folder containing the images to search")
    parser.add_argument("--target", type=Path, required=True,
                        help="Folder matches are copied to")
    parser.add_argument("--reference", type=Path, required=True,
                        help="Reference image or folder with reference images of the person to find")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Similarity threshold between 0 and 1 (default: 0.5)")
    parser.add_argument("--model", default="buffalo_l",
                        help="InsightFace model name (default: buffalo_l)")
    parser.add_argument("--cpu", action="store_true",
                        help="Use CPU instead of CUDA")
    parser.add_argument("--no-recursive", action="store_true",
                        help="Do not search subfolders")
    parser.add_argument("--flat", action="store_true",
                        help="Copy matches without subfolder structure (warning: identical file names are overwritten)")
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
        print(f"Warning: Could not read {path}.", file=sys.stderr)
        return []
    return [face.normed_embedding for face in app.get(image)]


def build_reference(app, paths):
    embeddings = []
    for path in paths:
        face_embeddings = embed(app, path)
        if not face_embeddings:
            print(f"Warning: No face found in {path}.", file=sys.stderr)
        embeddings.extend(face_embeddings)
    if not embeddings:
        sys.exit("Error: No face found in any reference image.")
    reference = np.mean(embeddings, axis=0)
    return reference / np.linalg.norm(reference)


def main():
    args = parse_args()

    if not args.source.exists():
        sys.exit(f"Error: Source {args.source} does not exist.")
    if not args.reference.exists():
        sys.exit(f"Error: Reference {args.reference} does not exist.")

    if not args.cpu:
        register_nvidia_dll_dirs()
        try:
            onnxruntime.preload_dlls()
        except AttributeError:
            pass
        print(f"Available providers: {onnxruntime.get_available_providers()}")

    providers = (["CPUExecutionProvider"] if args.cpu
                 else ["CUDAExecutionProvider", "CPUExecutionProvider"])
    app = FaceAnalysis(name=args.model, providers=providers)
    app.prepare(ctx_id=-1 if args.cpu else 0, det_size=(640, 640))

    reference_paths = collect_images(args.reference, recursive=True)
    if not reference_paths:
        sys.exit("Error: No reference images found.")
    reference = build_reference(app, reference_paths)
    print(f"Reference created from {len(reference_paths)} image(s).")

    images = collect_images(args.source, recursive=not args.no_recursive)
    if not images:
        sys.exit("Error: No images found in source.")
    total = len(images)
    print(f"Found {total} images. Searching with threshold {args.threshold} ...")

    args.target.mkdir(parents=True, exist_ok=True)
    matches = 0
    started = time.monotonic()
    last_update = started
    last_index = 0
    for index, path in enumerate(images, start=1):
        face_embeddings = embed(app, path)
        if face_embeddings:
            best = max(float(np.dot(reference, embedding)) for embedding in face_embeddings)
            if best >= args.threshold:
                if args.flat or args.source.is_file():
                    destination = args.target / path.name
                else:
                    destination = args.target / path.relative_to(args.source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                matches += 1
                print(f"\r{' ' * 60}\rMatch ({best:.3f}): {path} -> {destination}")
        now = time.monotonic()
        if now - last_update >= PROGRESS_INTERVAL_SECONDS or index == total:
            interval = now - last_update
            rate = (index - last_index) / interval if interval > 0 else 0.0
            print(f"\rSearched {index}/{total} images ({rate:.1f} img/s)   ",
                  end="", flush=True)
            last_update = now
            last_index = index

    elapsed = time.monotonic() - started
    average_rate = total / elapsed if elapsed > 0 else 0.0
    print(f"\nDone. Copied {matches} of {total} images to {args.target} "
          f"({average_rate:.1f} img/s average, {elapsed:.1f}s total).")


if __name__ == "__main__":
    main()
