# orOS models: large

Large model files that [orOS](https://useoros.online) downloads on the
person's device, only when the person asks for them, and runs there with
ONNX Runtime Web. Nothing a model sees or hears leaves the device. Each file
is an exact copy of its upstream release, and orOS checks it by SHA-256 (each
part and the whole file) before it keeps it.

Served from GitHub Pages: `https://koulaxizis.github.io/oros-models-large/`.
Smaller vision and speech models live in
[koulaxizis/oros-models-vision](https://github.com/koulaxizis/oros-models-vision),
translation models in [koulaxizis/oros-models](https://github.com/koulaxizis/oros-models);
separate repositories keep each site under GitHub Pages' 1 GB.

| Folder | What orOS does with it | Model | Licence | Download |
|---|---|---|---|---|
| `florence-2-base-ft/` | Photos: a photo's description; Writer and Layout: alt text (all on the device) | Microsoft Florence-2 base-ft, int8 ONNX export by onnx-community | MIT (model), Apache-2.0 (export) | ~263 MB |
| `whisper-small/` | Notes: Dictate; Assistant: voice input; Montage: subtitles (speech to text on the device, used where the browser has WebGPU) | OpenAI Whisper small, 4-bit ONNX export by onnx-community | MIT (model), Apache-2.0 (export) | ~300 MB |

Each folder has the licence of its files. `index.json` records, for every
file, its size and SHA-256, and for the Hugging Face copies the upstream
repository and the exact commit they came from.

## How the copies are made

`sources.json` lists what to copy. `tools/mirror.py` (Python standard library
only) downloads each file from the pinned upstream commit, checks it against
upstream (Hugging Face LFS files by their SHA-256, small files by their git
blob id) and writes `index.json`. A file over 95 MB (GitHub's limit is
100 MB per file) is stored as `<file>.part00`, `<file>.part01`, … of at most
95,000,000 bytes; `index.json` keeps the whole file's size and SHA-256 and
each part's, and orOS (`modelfetch.js`) joins the parts and checks both.
The workflow `.github/workflows/mirror.yml` runs `tools/test_mirror.py` and
the mirror when `sources.json` changes on a `claude/**` branch and commits
the result; on pull requests it only checks the hashes
(`python3 tools/mirror.py --check`).

The same tools as oros-models-vision; keep them in step.
