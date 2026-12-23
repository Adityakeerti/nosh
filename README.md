# Egg segmentation and tracking

Nosh Robotics computer vision intern take-home. SAM 2.1 Tiny provides point-prompted comparison masks. A separate OpenCV pipeline segments eggs from image pixels and supplies detections to a video tracker.

- [Report](REPORT.pdf)
- [Dataset inventory](results/dataset.json), [split manifest](results/split.csv), and [manual prompts](inputs/prompts.csv)
- [Development experiments](results/experiments.csv) and [frozen configuration](results/final_config.json)
- [Annotated tracking video](https://drive.google.com/file/d/1BlR0tuD1OmfTWgfcg5pSzb0SM9mL_B0E/view?usp=drive_link) and [tracking run summary](results/tracking.json)
- [Eval metrics](results/eval/metrics.json), [per-image scores](results/eval/per_image.csv), [distributions](results/eval/distribution.png), and [ranked examples](results/eval/examples)
- [Interview notes](INTERVIEW_NOTES.md)

## Setup

Use Python 3.12 on Linux, `uv`, `curl`, `unzip`, and FFmpeg with `libx264`. Video download also requires `yt-dlp` with access to the public source video. Run from the repository root.

The CPU lock reproduces the reference run. The CUDA option targets a Linux x86-64 machine with a compatible NVIDIA driver and installs CUDA-enabled PyTorch 2.8 from PyPI. Large CUDA dependency downloads failed on the submission machine, so the published SAM results were generated on CPU.

```bash
uv venv --python 3.12.14 .venv
source .venv/bin/activate

# Reproduce the submitted CPU reference run.
uv pip install -r requirements-cpu.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match

# For CUDA, use this command in a separate, clean virtual environment.
# uv pip install -r requirements.txt
# python -c 'import torch; print(torch.__version__); assert torch.cuda.is_available()'
```

## Run

```bash
bash sources.sh
python data_prep.py
python reference.py --device cpu
python evaluate.py dev
python evaluate.py eval --out outputs/reproduced-eval
python -m unittest discover -s tests -v
```

Use `python reference.py --device 0` with the CUDA environment. `sources.sh` downloads the assignment and extracts its hyperlink annotations with pypdf, downloads the exact alternative ZIP and verifies the ZIP and model checkpoint. The extracted Roboflow v1 page documents the corresponding classification data. The eval command refuses to reuse a directory with completed metrics. The checked-in eval results are from the single scoring run after dev config selection.

Run tracking with the frozen configuration and the supplied clip profile.

```bash
yt-dlp --no-playlist -f 136 -o data/source.mp4 'https://www.youtube.com/watch?v=Y4JyV94y2_A'
python track.py data/source.mp4 outputs/annotated.mp4 --official
ffmpeg -v error -i outputs/annotated.mp4 -f null -
```

The profile restricts detection to the tabletop and demonstration interval and adapts color/shape thresholds there. It leaves title and explanation cards in the MP4. Tracking CSV and JSON are written beside the video. For a different clip, omit `--official` to apply generic full-frame detection and association. To rebuild the report from the checked-in results, run `python report.py`.

## Outputs and interpretation

- `outputs/reference/ids/` contains 16-bit PNGs with 0 for background and the one-based prompt index for each SAM instance. `binary/` and `overlays/` contain the corresponding unions and visual checks. See [reference examples](results/reference_examples.jpg) for several audited scenes. [Reference audit](results/reference_audit.csv) records SAM quality scores, pixel areas, and statuses.
- `outputs/prediction/` contains classical eval instance IDs in the same PNG format. Error panels show agreement in green, extra foreground in red and missed foreground in blue.
- The split is 88 dev / 22 eval, using manually grouped capture scenes and DCT perceptual hashes. The reference contains SAM masks based on independent prompt points. Human contours were unavailable, so eval measures agreement with SAM.
- The tracking command writes the annotated video to `outputs/annotated.mp4`. The original footage is credited to MocomiKids.

## Sources and disclosure

- [Official assignment](https://drive.google.com/file/d/1_2_S2x3kiZKvrA0mOVVsSJ1OSJrVvY5m/view)
- Fire, [egg v1 on Roboflow Universe](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1) and [official ZIP](https://drive.google.com/file/d/1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv/view). Example source images are credited to Fire and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The displayed copies are resized and annotated.
- Meta [Segment Anything 2](https://github.com/facebookresearch/sam2) with the [Ultralytics tiny checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt).
- MocomiKids, [Raw and Boiled Egg Spinning](https://www.youtube.com/watch?v=Y4JyV94y2_A).

Codex assisted implementation, prompt and scene annotation, experiment design and execution, debugging, and report preparation. The repository records the parameters and measurements so the decisions can be reviewed and reproduced.
