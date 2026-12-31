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
- **Kein manuelles CUDA-Toolkit nötig:** Die benötigten CUDA-12.8-/cuDNN-9-DLLs
  werden über die pip-Extras `[cuda,cudnn]` mitinstalliert (siehe unten).

CUDA-Verfügbarkeit prüfen:

```bash
python -c "import onnxruntime; onnxruntime.preload_dlls(); print(onnxruntime.get_available_providers())"
```

Dort muss `CUDAExecutionProvider` auftauchen. Der endgültige Beweis ist der
Skriptlauf: Das Skript gibt die Provider beim Start aus – bleiben DLL-Fehler aus
und läuft die Suche deutlich schneller, arbeitet die GPU.

## Installation

```bash
pip install insightface opencv-python "numpy<2"
pip install "onnxruntime-gpu[cuda,cudnn]<1.27"
```

Wichtig:

- `onnxruntime-gpu` muss **nach** `insightface` installiert werden, damit die
  GPU-Variante aktiv ist (beide Pakete teilen sich den `onnxruntime`-Modulnamen).
- Die Versionsbegrenzung `<1.27` ist Absicht: Ab ONNX Runtime 1.27 werden die
  GPU-Pakete standardmäßig mit CUDA 13 gebaut, die Versionen 1.21–1.26 mit
  CUDA 12.8 und cuDNN 9 – letztere unterstützen die RTX 2070 sicher.
- Die Extras `[cuda,cudnn]` installieren die benötigten DLLs direkt nach;
  das Skript lädt sie beim Start automatisch nach (`onnxruntime.preload_dlls()`).
  Alternativ geht auch `pip install -r requirements.txt`.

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
  ONNX-Runtime-Version nicht zu den installierten CUDA-DLLs (z. B. meldet
  `cublas64_13.dll` einen CUDA-13-Build). Lösung: wie oben beschrieben auf
  `onnxruntime-gpu[cuda,cudnn]<1.27` wechseln. Hintergründe und die volle
  Versionsmatrix stehen in der [offiziellen Requirements-Tabelle](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).
- Warnungen wie ``FutureWarning: `rcond` parameter ...`` oder
  ``FutureWarning: `estimate` is deprecated`` stammen aus `insightface` selbst
  und sind harmlos.
