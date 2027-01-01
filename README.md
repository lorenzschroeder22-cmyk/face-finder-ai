# face-finder-ai

Python script that searches folders of images locally for a predefined face and
copies matches to another folder. Computation runs with InsightFace on the GPU
(CUDA), e.g. on an RTX 2070.

## How it works

1. A face embedding is computed from one reference image (or several). With
   multiple reference images, the mean embedding is used.
2. All images in the source folder (optionally including subfolders) are processed
   and their face embeddings are compared against the reference using cosine
   similarity.
3. Images above the threshold are copied to the target folder – optionally
   preserving the original subfolder structure.

While searching, a progress line shows the number of processed images and the
current rate in images per second.

## Requirements

- Python 3.9 or newer
- NVIDIA GPU with an up-to-date driver (RTX 2070 is supported)
- **No manual CUDA toolkit needed:** the required CUDA 12.8 / cuDNN 9 DLLs are
  installed via the pip extras `[cuda,cudnn]` (see below).

Check CUDA availability:

```bash
python -c "import onnxruntime; onnxruntime.preload_dlls(); print(onnxruntime.get_available_providers())"
```

`CUDAExecutionProvider` must appear in the list. The definitive proof is the
script run itself: the script prints the providers at startup – if no DLL errors
appear and the search is significantly faster, the GPU is being used.

## Installation

```bash
pip install insightface opencv-python "numpy<2"
pip install "onnxruntime-gpu[cuda,cudnn]<1.27"
```

Important:

- `onnxruntime-gpu` must be installed **after** `insightface` so that the GPU
  variant is active (both packages share the `onnxruntime` module name).
- The version cap `<1.27` is intentional: starting with ONNX Runtime 1.27, GPU
  packages are built with CUDA 13 by default, while versions 1.21–1.26 use
  CUDA 12.8 and cuDNN 9 – the latter definitely support the RTX 2070.
- The `[cuda,cudnn]` extras install the required DLLs directly; the script
  preloads them automatically at startup (`onnxruntime.preload_dlls()`).
  Alternatively, `pip install -r requirements.txt` works too.

On first start, the `buffalo_l` model is downloaded automatically to
`~/.insightface`.

## Usage

```bash
python face_finder.py \
    --source /path/to/images \
    --reference /path/to/reference.jpg \
    --target /path/to/matches
```

Options:

| Option | Description |
| --- | --- |
| `--source` | Folder with the images to search (required) |
| `--target` | Target folder for matches (required) |
| `--reference` | Reference image or folder with reference images (required) |
| `--threshold` | Similarity between 0 and 1, default `0.5` |
| `--model` | InsightFace model, default `buffalo_l` |
| `--cpu` | Use CPU instead of CUDA |
| `--no-recursive` | Do not search subfolders |
| `--flat` | Copy matches without subfolder structure |

Examples:

```bash
# Stricter search with multiple reference images
python face_finder.py --source ~/Photos --reference ~/References/ --target ~/Matches --threshold 0.6

# Top-level folder only, all matches directly in the target folder
python face_finder.py --source ~/Photos --reference ~/ref.jpg --target ~/Matches --no-recursive --flat
```

## Notes

- Reference images should show only the person being searched for, otherwise
  multiple faces will be mixed into the reference embedding.
- The threshold must be adjusted depending on model and image material: a higher
  value means fewer but more reliable matches; a lower value means more matches,
  including false positives. For `buffalo_l`, a starting value around `0.5` is
  common.
- The best face per image is scored; images without a detected face are skipped.
- Empty or corrupt image files are skipped with a warning instead of crashing.

## Troubleshooting

- If the search runs on CPU only despite `onnxruntime-gpu` being installed and
  reports errors like `Failed to load cublas64_*.dll` / `cudart64_*.dll`, the
  ONNX Runtime version does not match the installed CUDA DLLs (e.g. a missing
  `cublas64_13.dll` indicates a CUDA 13 build). Solution: switch to
  `onnxruntime-gpu[cuda,cudnn]<1.27` as described above. Background and the full
  version matrix are in the [official requirements table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).
- On Windows, if cuDNN 9 reports `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` or a
  missing `cudnn_engines_tensor_ir64_9.dll`, the script already registers the
  NVIDIA pip DLL directories automatically. If the error persists, check that
  `...\site-packages\nvidia\cudnn\bin` contains the `cudnn_*64_9.dll` files and
  reinstall with `pip install --force-reinstall nvidia-cudnn-cu12` if needed.
- Warnings like ``FutureWarning: `rcond` parameter ...`` or
  ``FutureWarning: `estimate` is deprecated`` come from `insightface` itself and
  are harmless.
