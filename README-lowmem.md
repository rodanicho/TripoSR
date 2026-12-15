# TripoSR for this 8 GB laptop

A local CPU inference runner for the official [TripoSR](https://github.com/VAST-AI-Research/TripoSR) model. Built for the detected Intel i7-3720QM, 8 GB RAM, and NVIDIA NVS 5200M with 1 GB VRAM, running Windows 11.

The NVS 5200M cannot run current PyTorch CUDA builds. The upstream default also requires roughly 6 GB VRAM. This runner uses the **CPU**, retaining the original pretrained model and 512px image conditioning. It does not train a smaller model or claim to accelerate this GPU. Expect minutes per image, potentially longer when Windows pages memory to disk.

## Download and run without building

Grab the ready-to-run Windows x64 build from [Releases](https://github.com/rodanicho/TripoSR/releases/latest). Two files are published:

| Download | Size | Contents |
| --- | ---: | --- |
| `Lowmem-win64.zip` | ~17 MB | Desktop app, CPU engine, ONNX Runtime and licenses |
| `TripoSR-onnx-fp32.zip` | ~1.5 GB | Converted float32 model (the official weights, no Python needed) |

Extract both into the same folder so the layout is:

```
Lowmem.exe
native\bin\lowmem.exe, onnxruntime.dll
models\onnx-fp32\*.onnx, manifest.txt
examples\chair.png
```

Then double-click **Lowmem.exe**. Windows 10/11 x64 with the built-in .NET Framework 4.x is the only requirement: no Python, CUDA or GPU. The model bundle is the official TripoSR checkpoint converted once to ONNX; it is not a smaller or retrained model. Generated GLB files open in Blender, and the licence files for every bundled component are included.

## C++17 and ONNX Runtime (Windows x64)

Open PowerShell in `lowmem`. If you already have `native/bin/lowmem.exe`, its DLLs and a complete `models/onnx-fp32` folder, skip straight to **Run**. The native executable works offline without Python or CUDA.

### One-time setup and conversion

Use `uv` and MSYS2 UCRT64 `g++` on PATH. The build script fetches pinned sources for ONNX Runtime 1.20.1, stb_image and PyMCubes, copies the CPU DLL from the Python package, then compiles and runs a sphere test. It also accepts `-Compiler C:\msys64\ucrt64\bin\g++.exe` and `-RuntimeDll <path>`. No separate SDK or CMake installation is needed.

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
uv pip install --python .venv/Scripts/python.exe -r requirements-export.txt
powershell -ExecutionPolicy Bypass -File .\build-native.ps1
.\.venv\Scripts\python.exe run_lowmem.py --download-only
.\.venv\Scripts\python.exe export_onnx.py --offline
```

Allow about 3.4 GB for the official checkpoint plus the float32 ONNX bundle, in addition to the environment and temporary files. `--download-only` resumes the default `models/TripoSR/model.ckpt.part` and verifies the size and SHA-256 before renaming it. If interrupted, repeat the interrupted command. A previously cached Hugging Face checkpoint can also be used. The DINO configuration must be cached for offline conversion.

Conversion runs on CPU, uses more RAM than native inference and can take several minutes. The exporter checks every ONNX stage against PyTorch before publishing `manifest.txt`. It rechecks completed stages when resuming with the same settings. Fixed-size tracing warnings for the token dimension are expected. Only the decoder's point count is dynamic. ONNX 1.16.1 is pinned because the newer exporter wheels tested here failed to initialize on this laptop.

### Windows desktop app

Double-click **Lowmem.exe** in the project root. If building from source, run `powershell -ExecutionPolicy Bypass -File .\build-gui.ps1` once after the native setup above. The app uses the built-in Windows .NET Framework and launches `native/bin/lowmem.exe` for generation. Leave the executable beside the `models` and `native` folders.

1. Drag in one PNG or JPEG, click the image area to browse, or choose **Try example**. Use a transparent PNG for best results; opaque images keep their background.
2. Pick a mesh detail level and click **Generate 3D**. Balanced (96³) is the default. You can cancel while the model runs.
3. Drag to rotate the clay preview and scroll to zoom. **Open in Blender** imports the colored GLB into a new Blender process. **Save GLB as…** makes a copy; **Open folder** shows the automatic save in `output/studio/`.

Images are processed locally. Each generation uses a separate output folder. The temporary input copy is removed when generation finishes or is cancelled.

### Run from PowerShell

```powershell
.\native\bin\lowmem.exe examples\chair.png --output output\chair\mesh.glb
```

Use a transparent PNG of one object. Native preprocessing crops the foreground, centers it at 85% scale, composites over gray and resizes to 512px. For opaque images already prepared on gray, add `--keep-background`. Native mode skips EXIF rotation, automatic background removal and the Python runner's intermediate 1024px thumbnail for very large cutouts. For exact parity on those images, use Python's saved `input.png` with `--keep-background`.

Open `output/chair/mesh.glb` using Blender **File → Import → glTF 2.0**. Use Material Preview for the vertex colors. The GLB stores Z-up model coordinates with a node rotation into glTF Y-up. `mesh.json` records extraction settings, mesh counts, elapsed seconds and the Windows process peak working set in MiB. Choose a different output path per image to keep previous results.

Defaults: `--threads 2 --resolution 64 --chunk-size 2048`. Try resolution 96 or 128 for finer geometry. The 12 vision layers and 16 transformer blocks use separate sessions, with attention queries sliced into 128 tokens and feed-forward work into 256 tokens during export. The decoder reuses chunk buffers and keeps one scalar density grid. `--chunk-size` changes sampling memory, not the image or transformer stages.

### Measured on this laptop

With official float32 weights, `examples/chair.png`, two threads and 2,048-point chunks:

| Grid | Time | Peak working set | Vertices | Triangles |
| --- | ---: | ---: | ---: | ---: |
| 64³ with diagnostic dumps | 71.8 s | 793.5 MiB | 2,432 | 4,864 |
| 96³ without dumps | 76.1 s | 793.5 MiB | 5,712 | 11,424 |

These are single native runs, excluding conversion. Both meshes were watertight and single-component. Blender 3.6.9 imported the 64³ mesh with vertex colors. Its 2,994 occupied grid points matched the PyTorch reference exactly at threshold 25. The mean absolute difference in vertex colors was 9.18e-7 on a 0–1 scale. These checks measure agreement with the original model, not the accuracy of its predicted unseen surfaces.

### Validate the native executable

The following commands use **synthetic weights** and need no pretrained download. They check a tiny ViT, transformer, triplanes, density and colors against PyTorch, including uneven chunks. They also test preprocessing and GLB winding. Run the fixture export only once per output directory.

```powershell
.\.venv\Scripts\python.exe export_onnx.py --fixture --offline --attention-chunk 13 --ff-chunk 18
.\.venv\Scripts\python.exe verify_native.py
```

For an optional full-model comparison, save intermediate tensors (roughly 225 MiB of extra disk at 64³) and then run the Python reference separately:

```powershell
.\native\bin\lowmem.exe examples\chair.png --output output\chair\mesh.glb --dump output\chair\dump
.\.venv\Scripts\python.exe verify_native.py --real examples\chair.png output\chair\mesh.glb output\chair\dump
```

## Python reference setup

Open PowerShell in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

This uses `uv` to install an isolated Python 3.11 environment, the Windows PyTorch 2.7.1 wheel from PyPI, and dependencies. Inference always runs on CPU. Your system Python is unchanged. The fork is based on upstream commit `107cefdc244c39106fa830359024f6a2f1c78871`. No CUDA toolkit or C++ compiler is required. The local checkout is named `lowmem`.

The first inference downloads the official model checkpoint (about 1.68 GB) and small configuration files from Hugging Face. Allow several GB of disk space for the environment, download cache, and model. To cache model files ahead of time:

```powershell
.\.venv\Scripts\python.exe .\run_lowmem.py --download-only
```

## Generate a model with Python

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

Model revision: `stabilityai/TripoSR@5b521936b01fbe1890f6f9baed0254ab6351c04a`. The upstream source and weights are MIT licensed; see `LICENSE`. The fork loads `rembg` lazily and initializes the tokenizer's two nonpersistent normalization buffers on CPU for meta-device construction. The native build copies ONNX Runtime, stb and PyMCubes licenses into `native/bin`.
