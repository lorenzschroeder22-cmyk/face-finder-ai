# face-finder-ai

Python-Skript, das Ordner mit Bildern lokal nach einem vorher definierten Gesicht
durchsucht und Treffer in einen anderen Ordner kopiert. Die Berechnung läuft mit
InsightFace auf der GPU (CUDA), z. B. auf einer RTX 2070.

## Funktionsweise

1. Aus einem Referenzbild (oder mehreren) wird ein Gesichts-Embedding berechnet.
   Bei mehreren Referenzbildern wird der Mittelwert gebildet.
2. Alle Bilder im Quellordner (optional inkl. Unterordner) werden erkannt und
   ihre Gesichts-Embeddings per Cosinus-Ähnlichkeit mit der Referenz verglichen.
3. Bilder ab dem Schwellenwert werden in den Zielordner kopiert – auf Wunsch mit
   der ursprünglichen Unterordner-Struktur.

## Voraussetzungen

- Python 3.9 oder neuer
- NVIDIA-Grafikkarte mit aktuellem Treiber (RTX 2070 wird unterstützt)
- CUDA 11.8 oder 12.x und passendes cuDNN (für `onnxruntime-gpu`)

CUDA-Verfügbarkeit prüfen:

```bash
python -c "import onnxruntime; print(onnxruntime.get_available_providers())"
```

Dort muss `CUDAExecutionProvider` auftauchen.

## Installation

```bash
pip install insightface opencv-python "numpy<2"
pip install onnxruntime-gpu
```

Wichtig: `onnxruntime-gpu` muss **nach** `insightface` installiert werden, damit
die GPU-Variante von ONNX Runtime aktiv ist (beide Pakete teilen sich den
`onnxruntime`-Modulnamen). Alternativ geht auch `pip install -r requirements.txt`.

Beim ersten Start wird das Modell `buffalo_l` automatisch nach `~/.insightface`
geladen.

## Verwendung

```bash
python face_finder.py \
    --source /pfad/zu/bildern \
    --reference /pfad/zu/referenz.jpg \
    --target /pfad/zu/treffer
```

Optionen:

| Option | Beschreibung |
| --- | --- |
| `--source` | Ordner mit den zu durchsuchenden Bildern (Pflicht) |
| `--target` | Zielordner für Treffer (Pflicht) |
| `--reference` | Referenzbild oder Ordner mit Referenzbildern (Pflicht) |
| `--threshold` | Ähnlichkeit zwischen 0 und 1, Standard `0.5` |
| `--model` | InsightFace-Modell, Standard `buffalo_l` |
| `--cpu` | CPU statt CUDA verwenden |
| `--no-recursive` | Unterordner nicht durchsuchen |
| `--flat` | Treffer ohne Unterordner-Struktur kopieren |

Beispiele:

```bash
# Strengere Suche mit mehreren Referenzbildern
python face_finder.py --source ~/Fotos --reference ~/Referenzen/ --target ~/Treffer --threshold 0.6

# Nur oberster Ordner, alle Treffer direkt in den Zielordner
python face_finder.py --source ~/Fotos --reference ~/ref.jpg --target ~/Treffer --no-recursive --flat
```

## Hinweise

- Die Referenzbilder sollten nur die gesuchte Person zeigen, da sonst mehrere
  Gesichter vermischt werden.
- Der Schwellenwert ist je nach Modell und Bildmaterial anzupassen: höherer Wert =
  weniger, aber sicherere Treffer; niedriger Wert = mehr Treffer, auch Fehltreffer.
  Für `buffalo_l` ist ein Startwert um `0.5` üblich.
- Pro Bild wird das beste Gesicht gewertet; Bilder ohne erkanntes Gesicht werden
  übersprungen.

## Problembehandlung

- Läuft die Suche trotz installiertem `onnxruntime-gpu` nur auf der CPU und meldet
  Fehler wie `Failed to load cublas64_*.dll` / `cudart64_*.dll`, passt die
  installierte CUDA-/cuDNN-Version nicht zur ONNX-Runtime-Version. Die nötigen
  Versionen stehen in der [offiziellen Requirements-Tabelle](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).
  Alternativ eine ältere `onnxruntime-gpu`-Version installieren, die zum
  vorhandenen CUDA-Toolkit passt.
- Warnungen wie ``FutureWarning: `rcond` parameter ...`` oder
  ``FutureWarning: `estimate` is deprecated`` stammen aus `insightface` selbst
  und sind harmlos.
