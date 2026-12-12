# TripoSR for this 8 GB laptop

A local CPU inference runner for the official [TripoSR](https://github.com/VAST-AI-Research/TripoSR) model. Built for the detected Intel i7-3720QM, 8 GB RAM, and NVIDIA NVS 5200M with 1 GB VRAM, running Windows 11.

The NVS 5200M cannot run current PyTorch CUDA builds. The upstream default also requires roughly 6 GB VRAM. This runner uses the **CPU**, retaining the original pretrained model and 512px image conditioning. It does not train a smaller model or claim to accelerate this GPU. Expect minutes per image, potentially longer when Windows pages memory to disk.

## Setup

Open PowerShell in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

This uses `uv` to install an isolated Python 3.11 environment, the Windows PyTorch 2.7.1 wheel from PyPI, and dependencies. Inference always runs on CPU. Your system Python is unchanged. The fork is based on upstream commit `107cefdc244c39106fa830359024f6a2f1c78871`. No CUDA toolkit or C++ compiler is required. The local checkout is named `lowmem`.

The first inference downloads the official model checkpoint (about 1.68 GB) and small configuration files from Hugging Face. Allow several GB of disk space for the environment, download cache, and model. To cache model files ahead of time:

```powershell
.\.venv\Scripts\python.exe .\run_lowmem.py --download-only
```

## Generate a model

Use a transparent PNG containing one centered object:

```powershell
.\run.ps1 .\examples\chair.png
.\run.ps1 C:\images\object.png -Preset balanced
```

The default `preview` preset uses a 64³ extraction grid. `balanced` uses 96³ and `detail` uses 128³. Higher grids capture more detail but increase extraction time approximately with the cube of the resolution. Changing these grids does not reduce the memory used for image encoding or transformer inference.

Outputs go to `output/<image>-<timestamp>/`:

- `mesh.glb`: geometry with vertex colors; import in Blender using **File → Import → glTF 2.0**.
- `input.png`: the processed image actually passed to the model.
- `run.json`: elapsed time, mesh counts, settings, and process peak working set.

TripoSR predicts unseen surfaces from one image. Clean, isolated objects work better than full scenes, and predicted back surfaces may be inaccurate.

## Images with backgrounds

Install the optional CPU background remover:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -BackgroundRemoval
.\run.ps1 C:\images\photo.jpg -RemoveBackground
```

The runner uses the small `u2netp` remover in a separate process, which exits before reconstruction to release its memory. The remover's model downloads on first use. Existing alpha transparency is used directly. For an RGB image that already has a gray background and a properly sized object, skip removal explicitly:

```powershell
.\run.ps1 C:\images\prepared.jpg -NoRemoveBackground
```

## Memory controls

- Checkpoint tensors use PyTorch `mmap=True` and `weights_only=True`.
- The image encoder, transformer blocks, and triplane upsampler run in stages. The checkpoint stays mapped; Windows controls which mapped pages remain resident. This is not a hard RAM limit.
- Transformer feed-forward layers run in groups of 256 tokens. PyTorch's native scaled dot-product attention is used.
- Mesh extraction generates coordinate chunks instead of allocating all grid coordinates and decoder outputs together. Only the scalar density grid is retained.
- Mesh extraction uses scikit-image CPU marching cubes instead of compiling `torchmcubes`.
- Background removal is optional and imported lazily. Gradio, video rendering, texture baking, xatlas, and OpenGL are not loaded by this runner. Color is stored per vertex.
- Two CPU threads are used by default to keep the laptop responsive. The model uses float32 because this older CPU has no fast float16/bfloat16 instructions.

For direct controls:

```powershell
.\.venv\Scripts\python.exe .\run_lowmem.py C:\images\object.png --resolution 64 --chunk-size 1024 --threads 2 --format glb
.\.venv\Scripts\python.exe .\run_lowmem.py --diagnose
```

The implementation checks can be run without downloading the model:

```powershell
.\.venv\Scripts\python.exe .\verify_lowmem.py
```

These compare staged transformer inference with the original forward pass and check mesh coordinates, face orientation, colors, and GLB export using a known surface.

Both checks passed on the target i7-3720QM with CPU-only PyTorch 2.7.1. The dependency consistency check and CPU attention smoke test also passed. These small tests do not establish the full pretrained model's peak RAM use or reconstruction time; those require a complete checkpoint and an actual image run.

After downloading the checkpoint and DINO configuration, add `--offline` to avoid network requests. You can also provide `--model-dir C:\models\TripoSR` containing `config.yaml` and `model.ckpt`; DINO's small configuration must still be cached. A checkpoint placed at `models/TripoSR/model.ckpt` with its matching `config.yaml` is detected automatically.

Close memory-heavy applications before inference. Keep Windows' page file enabled. On this machine only about 1.8 GB of physical RAM was free at initial inspection, so memory pressure and elapsed time depend heavily on other running applications. If extraction is slow, start with `preview`; reducing `--chunk-size` affects extraction memory, not transformer weight memory.

## Source and licenses

Model revision: `stabilityai/TripoSR@5b521936b01fbe1890f6f9baed0254ab6351c04a`. The upstream source and weights are MIT licensed; see `LICENSE`. The only upstream source adjustment makes `rembg` an optional lazy import in `tsr/utils.py`.
