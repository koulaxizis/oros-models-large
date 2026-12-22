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
| `whisper-small/` | Notes: Dictate; Assistant: voice input (speech to text on the device, used where the browser has WebGPU) | OpenAI Whisper small, 4-bit ONNX export by onnx-community | MIT (model), Apache-2.0 (export) | ~300 MB |
| `realesrgan/` | Photo Lab: Enlarge with AI 2×/4× with a Noise removal slider (on the device) | Real-ESRGAN general x4v3 and wdn-x4v3 in one graph, written by `tools/convert_realesrgan.py --wdn` | BSD-3-Clause | ~9.7 MB |
| `birefnet-lite/` | Photo Lab and Atelier: Remove background, high quality (on the device, with the browser's graphics card) | BiRefNet lite (Peng Zheng et al.), fp16 ONNX export by onnx-community | MIT | ~115 MB |
| `libreoffice/` | Converter, Files, Writer, Spreadsheet, Slides: PDF with the exact layout and old .doc/.xls/.ppt, with the optional office pack on computers (on the device, nothing is sent) | LibreOffice compiled to WebAssembly, npm `@bentopdf/libreoffice-wasm` 2.3.1 (the two gzip files as published; orOS ships the small JavaScript files itself) | MPL-2.0 ([source](https://www.libreoffice.org/about-us/source-code/)) | ~77 MB |
| `lensfun/` | Photo Lab: Lens correction (distortion, colour fringes, vignetting from the camera's and lens's data) | The Lensfun lens database (1,580 lenses, 1,062 cameras), written as one JSON by `tools/lensfun_db.py` | CC BY-SA 3.0 | ~1 MB (~300 KB on the wire) |

Each folder has the licence of its files. `index.json` records, for every
file, its size and SHA-256, and for the Hugging Face copies the upstream
repository and the exact commit they came from.

## How the copies are made

`sources.json` lists what to copy. `tools/mirror.py` (Python standard library
only) downloads each file from the pinned upstream commit, checks it against
upstream (Hugging Face LFS files by their SHA-256, small files by their git
blob id; an npm package's tarball by the registry's sha512 integrity, taking
out only the named files) and writes `index.json`. A file over 95 MB (GitHub's limit is
100 MB per file) is stored as `<file>.part00`, `<file>.part01`, … of at most
95,000,000 bytes; `index.json` keeps the whole file's size and SHA-256 and
each part's, and orOS (`modelfetch.js`) joins the parts and checks both.
The workflow `.github/workflows/mirror.yml` runs `tools/test_mirror.py` and
the mirror when `sources.json` changes on a `claude/**` branch and commits
the result; on pull requests it only checks the hashes
(`python3 tools/mirror.py --check`).

The same tools as oros-models-vision; keep them in step.

## `realesrgan/` is not a copy

Real-ESRGAN publishes only PyTorch `.pth` files. `tools/convert_realesrgan.py`
(numpy and onnx only, no PyTorch) reads `realesr-general-x4v3.pth` and
`realesr-general-wdn-x4v3.pth` from the v0.2.5.0 release, checks their
SHA-256 and writes one ONNX graph with a second input `dn` (0..1, the
denoise strength): every weight is `wdn + dn × (x4v3 − wdn)`, Real-ESRGAN's
own weight mixing. `dn` 1 gives exactly the one-model graph that
koulaxizis/oros-models-vision serves (`realesrgan/realesr-general-x4v3.onnx`,
same tool without `--wdn`). The output is byte for byte reproducible:

    python3 tools/convert_realesrgan.py realesr-general-x4v3.pth \
        realesrgan/realesr-general-dni-x4v3.onnx \
        --sha 8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292 \
        --wdn realesr-general-wdn-x4v3.pth \
        --wdn-sha 1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca

## `lensfun/` is an adaptation

The [Lensfun](https://github.com/lensfun/lensfun) database is a folder of XML
files. `tools/lensfun_db.py` (Python standard library) reads `data/db` at the
commit named in `sources.json` and writes `lensfun/lensfun.json`: cameras,
mount compatibilities and every calibrated lens, with each number as written.
It keeps the untranslated names only and, of vignetting rows that differ only
in the distance, the farthest one. The result is shared under the database's
licence, CC BY-SA 3.0 (`lensfun/LICENSE`). To make it again:

    git clone https://github.com/lensfun/lensfun && git -C lensfun checkout <commit>
    python3 -I tools/lensfun_db.py lensfun/data/db lensfun/lensfun.json --commit <commit>
