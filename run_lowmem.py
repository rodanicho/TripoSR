"""CPU TripoSR inference with mmap weights, staged modules and streamed density."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT
MODEL_REVISION = "5b521936b01fbe1890f6f9baed0254ab6351c04a"
MODEL_BYTES = 1677246742
MODEL_SHA256 = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"
PRESETS = {"preview": 64, "balanced": 96, "detail": 128}
LOG = logging.getLogger("lowmem")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, nargs="?")
    p.add_argument("--preset", choices=PRESETS, default="preview")
    p.add_argument("--resolution", type=int, help="Mesh grid size, 32–256. Does not change image conditioning.")
    p.add_argument("--chunk-size", type=int, default=2048)
    p.add_argument("--threads", type=int, default=2, help="CPU threads; 2 keeps this laptop responsive.")
    p.add_argument("--background", choices=("auto", "remove", "keep"), default="auto")
    p.add_argument("--foreground-ratio", type=float, default=0.85)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--model-dir", type=Path, help="Local directory containing config.yaml and model.ckpt.")
    p.add_argument("--format", choices=("glb", "obj", "ply"), default="glb")
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--offline", action="store_true", help="Use cached model and DINO configuration only.")
    return p


def fetch_checkpoint(directory):
    """Resume interrupted transfers without truncating the last successful bytes."""
    import requests
    from filelock import FileLock
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'model.ckpt'
    partial = directory / 'model.ckpt.part'
    url = f'https://huggingface.co/stabilityai/TripoSR/resolve/{MODEL_REVISION}/model.ckpt'
    with FileLock(str(target) + '.lock', timeout=0):
        if target.exists() and target.stat().st_size < MODEL_BYTES:
            if partial.exists():
                raise ValueError('Both model.ckpt and model.ckpt.part are incomplete. Keep the valid prefix as model.ckpt.part.')
            target.rename(partial)
        if not target.exists():
            for attempt in range(6):
                offset = partial.stat().st_size if partial.exists() else 0
                if offset >= MODEL_BYTES:
                    break
                LOG.info('Requesting checkpoint at byte %d of %d', offset, MODEL_BYTES)
                try:
                    with requests.get(url, headers={'Range': f'bytes={offset}-', 'Accept-Encoding': 'identity'},
                                      stream=True, timeout=(30, 90)) as response:
                        response.raise_for_status()
                        if response.status_code == 206:
                            region = response.headers.get('Content-Range', '')
                            if not region.startswith(f'bytes {offset}-') or not region.endswith(f'/{MODEL_BYTES}'):
                                raise ValueError('Unexpected checkpoint byte range; partial file preserved.')
                        elif offset or response.status_code != 200:
                            raise ValueError('Server did not honor resume; partial file preserved.')
                        with partial.open('ab') as stream:
                            for chunk in response.iter_content(256 * 1024):
                                if stream.tell() + len(chunk) > MODEL_BYTES:
                                    raise ValueError('Checkpoint exceeds expected length.')
                                stream.write(chunk)
                except requests.RequestException as exc:
                    LOG.warning('Transfer interrupted (%s). Preserving partial download.', type(exc).__name__)
                    if attempt == 5:
                        raise OSError('Transfer failed. Rerun --download-only to resume.') from exc
                    time.sleep(min(2 ** attempt, 15))
        candidate = target if target.exists() else partial
        if candidate.stat().st_size != MODEL_BYTES:
            raise ValueError('Incomplete checkpoint. Rerun --download-only to resume.')
        with candidate.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != MODEL_SHA256:
                raise ValueError(f'Checkpoint checksum mismatch: {candidate}. Move it aside before retrying.')
        if candidate == partial:
            partial.replace(target)
        LOG.info('Verified official checkpoint SHA-256.')


def model_files(args):
    local = args.model_dir
    default = ROOT / 'models/TripoSR'
    if local is None:
        local = default
        if not any((default / name).exists() for name in ('model.ckpt', 'model.ckpt.part')):
            # Reuse an existing Hub cache without downloading a second 1.68 GB copy.
            from huggingface_hub import try_to_load_from_cache
            cached = [try_to_load_from_cache('stabilityai/TripoSR', name, revision=MODEL_REVISION)
                      for name in ('config.yaml', 'model.ckpt')]
            if all(isinstance(path, str) for path in cached) and Path(cached[1]).stat().st_size == MODEL_BYTES:
                return tuple(map(Path, cached))
        if not args.offline:
            if not (local / 'config.yaml').exists():
                from huggingface_hub import hf_hub_download
                hf_hub_download('stabilityai/TripoSR', 'config.yaml', revision=MODEL_REVISION, local_dir=local)
            if getattr(args, 'download_only', False) or not (local / 'model.ckpt').is_file():
                fetch_checkpoint(local)
    config, weights = local / 'config.yaml', local / 'model.ckpt'
    if not config.is_file() or not weights.is_file() or weights.stat().st_size != MODEL_BYTES:
        raise ValueError('Expected config.yaml and the complete official model.ckpt. Run run_lowmem.py --download-only to resume the default download.')
    return config, weights


def remove_background_worker(source, target):
    # A separate process releases ONNX/Numba memory before model inference starts.
    from PIL import Image
    import rembg
    session = rembg.new_session("u2netp", providers=["CPUExecutionProvider"])
    with Image.open(source) as image:
        image.thumbnail((1024, 1024))
        rembg.remove(image, session=session).save(target)


def prepare_image(args, destination):
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    transparent = image.getextrema()[3][0] < 255
    if not transparent and args.background != "keep":
        if importlib.util.find_spec("rembg") is None:
            raise ValueError("This image has no transparency. Install optional removal with "
                             "setup.ps1 -BackgroundRemoval, or use --background keep for a "
                             "prepared image with a gray background.")
        removed = destination / "foreground.png"
        LOG.info("Removing background with the small u2netp model in a separate process...")
        subprocess.run([sys.executable, str(Path(__file__).resolve()),
                        "_remove_background", str(args.image.resolve()), str(removed)], check=True)
        with Image.open(removed) as source:
            image = source.convert("RGBA")
        transparent = True
    if transparent:
        bbox = image.getchannel("A").getbbox()
        if bbox is None:
            raise ValueError("The image is fully transparent; no foreground was found.")
        image = image.crop(bbox)
        image.thumbnail((1024, 1024))
        size = max(1, round(max(image.size) / args.foreground_ratio))
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
        array = np.asarray(canvas, dtype=np.float32) / 255.0
        rgb = array[..., :3] * array[..., 3:] + 0.5 * (1 - array[..., 3:])
        image = Image.fromarray((rgb * 255).astype(np.uint8))
    else:
        image = image.convert("RGB")
    image.save(destination / "input.png")
    return image


class StagedWeights:
    def __init__(self, path):
        import torch
        LOG.info("Opening checkpoint with mmap (no full duplicate in RAM)...")
        self.state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    def bind(self, module, prefix):
        prefix += "."
        state = {k[len(prefix):]: v for k, v in self.state.items() if k.startswith(prefix)}
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval()


def make_module(class_name, config, weights, prefix):
    import torch
    from tsr.utils import find_class
    with torch.device("meta"):
        module = find_class(class_name)(config)
    return weights.bind(module, prefix)


def infer_scene(config, weights, image):
    import torch
    from tsr.utils import ImagePreprocessor, find_class
    LOG.info("Encoding image at the original 512px conditioning resolution...")
    tokenizer = make_module(config.image_tokenizer_cls, config.image_tokenizer, weights, "image_tokenizer")
    pixels = ImagePreprocessor()([image], config.cond_image_size)[:, None]
    encoded = tokenizer(pixels.permute(0, 1, 4, 2, 3))
    encoded = encoded.permute(0, 1, 3, 2).flatten(1, 2).contiguous()
    del tokenizer, pixels
    gc.collect()

    tokenizer = make_module(config.tokenizer_cls, config.tokenizer, weights, "tokenizer")
    tokens = tokenizer(1)
    plane_size = config.tokenizer.plane_size
    del tokenizer
    tokens = infer_backbone(config, weights, tokens, encoded)
    del encoded
    gc.collect()
    LOG.info("Upsampling triplanes...")
    post = make_module(config.post_processor_cls, config.post_processor, weights, "post_processor")
    planes = tokens.reshape(1, tokens.shape[1], 3, plane_size, plane_size).permute(0, 2, 1, 3, 4)
    scene = post(planes)[0].contiguous()
    del post, tokens, planes
    gc.collect()
    return scene


def infer_backbone(config, weights, tokens, encoded):
    import torch
    from tsr.utils import find_class
    with torch.device("meta"):
        backbone = find_class(config.backbone_cls)(config.backbone)
    weights.bind(backbone.norm, "backbone.norm")
    weights.bind(backbone.proj_in, "backbone.proj_in")
    residual = tokens
    hidden = backbone.proj_in(backbone.norm(tokens).permute(0, 2, 1))
    backbone.norm.to("meta")
    backbone.proj_in.to("meta")
    del tokens
    for i, block in enumerate(backbone.transformer_blocks):
        LOG.info("Transformer block %d/%d", i + 1, len(backbone.transformer_blocks))
        weights.bind(block, f"backbone.transformer_blocks.{i}")
        block.set_chunk_feed_forward(math.gcd(256, hidden.shape[1]), dim=1)
        hidden = block(hidden, encoder_hidden_states=encoded)
        block.to("meta")
    weights.bind(backbone.proj_out, "backbone.proj_out")
    tokens = backbone.proj_out(hidden).permute(0, 2, 1).contiguous() + residual
    return tokens


def extract_mesh(config, weights, scene, resolution, chunk_size, threshold=25.0):
    import numpy as np
    import torch
    import trimesh
    from skimage.measure import marching_cubes
    from tsr.utils import find_class
    decoder = make_module(config.decoder_cls, config.decoder, weights, "decoder")
    renderer = find_class(config.renderer_cls)(config.renderer).eval()
    renderer.set_chunk_size(chunk_size)
    radius = float(config.renderer.radius)
    total = resolution ** 3
    density = np.empty(total, dtype=np.float32)
    LOG.info("Sampling %d³ density grid in chunks of %d...", resolution, chunk_size)
    next_progress = 10
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        ids = torch.arange(start, end)
        positions = torch.stack((ids // (resolution * resolution),
                                 (ids // resolution) % resolution, ids % resolution), dim=-1).float()
        positions = positions * (2 * radius / (resolution - 1)) - radius
        values = renderer.query_triplane(decoder, positions, scene)["density_act"]
        density[start:end] = values.flatten().numpy()
        progress = end * 100 // total
        if progress >= next_progress:
            LOG.info("Density sampling %d%%", progress)
            next_progress += 10
    if not np.isfinite(density).all():
        raise ValueError("Model produced nonfinite density values.")
    if not density.min() < threshold < density.max():
        raise ValueError("No surface found at the model's density threshold. Check input image.")
    # Upstream's helper negates its input again: the final field is density - threshold.
    # scikit-image returns coordinates in array (x, y, z) order directly.
    vertices, faces, _, _ = marching_cubes(
        density.reshape((resolution,) * 3), level=threshold,
        spacing=(2 * radius / (resolution - 1),) * 3,
        gradient_direction="ascent")
    vertices = (vertices - radius).astype(np.float32)
    colors = np.empty((len(vertices), 3), dtype=np.float32)
    for start in range(0, len(vertices), chunk_size):
        end = min(start + chunk_size, len(vertices))
        colors[start:end] = renderer.query_triplane(
            decoder, torch.from_numpy(vertices[start:end].copy()), scene)["color"].numpy()
    return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False)


def diagnose():
    import platform
    import psutil
    import torch
    info = {
        "python": platform.python_version(), "torch": torch.__version__,
        "device": "cpu", "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "available_ram_gb": round(psutil.virtual_memory().available / 2**30, 2),
        "physical_cores": psutil.cpu_count(logical=False),
        "background_removal_installed": importlib.util.find_spec("rembg") is not None,
    }
    # Exercise CPU instructions used during inference, not just imports.
    x = torch.randn(1, 2, 8, 64)
    torch.nn.functional.scaled_dot_product_attention(x, x, x)
    print(json.dumps(info, indent=2))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parser().parse_args()
    resolution = args.resolution if args.resolution is not None else PRESETS[args.preset]
    if not 32 <= resolution <= 256 or args.chunk_size < 1 or args.threads < 1:
        raise ValueError("Resolution must be 32–256; chunk size and threads must be positive.")
    if not 0 < args.foreground_ratio <= 1:
        raise ValueError("Foreground ratio must be in (0, 1].")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.diagnose:
        diagnose()
        return
    if not (UPSTREAM / "tsr/utils.py").is_file():
        raise ValueError("Upstream source is missing. Run setup.ps1 first.")
    sys.path.insert(0, str(UPSTREAM))
    if args.download_only:
        model_files(args)
        from huggingface_hub import hf_hub_download
        hf_hub_download("facebook/dino-vitb16", "config.json", local_files_only=args.offline)
        LOG.info("TripoSR weights and DINO config cached.")
        return
    if args.image is None or not args.image.is_file():
        raise ValueError("Provide an existing input image.")
    destination = args.output_dir or ROOT / "output" / f"{args.image.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    destination.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    image = prepare_image(args, destination)
    import torch
    import psutil
    from omegaconf import OmegaConf
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    LOG.info("CPU mode, %d threads, %.2f GiB RAM available", args.threads,
             psutil.virtual_memory().available / 2**30)
    config_path, weight_path = model_files(args)
    config = OmegaConf.load(config_path)
    OmegaConf.resolve(config)
    with torch.inference_mode():
        weights = StagedWeights(weight_path)
        scene = infer_scene(config, weights, image)
        mesh = extract_mesh(config, weights, scene, resolution, args.chunk_size)
    target = destination / f"mesh.{args.format}"
    mesh.export(target)
    process_memory = psutil.Process().memory_info()
    report = {
        "mesh": str(target.resolve()), "device": "cpu", "threads": args.threads,
        "resolution": resolution, "chunk_size": args.chunk_size,
        "vertices": len(mesh.vertices), "faces": len(mesh.faces),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "peak_working_set_mb": round(getattr(process_memory, "peak_wset", process_memory.rss) / 2**20, 1),
        "model_revision": MODEL_REVISION,
    }
    (destination / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOG.info("Saved %s (%d vertices, %d faces) in %.1f seconds", target, len(mesh.vertices),
             len(mesh.faces), report["elapsed_seconds"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_remove_background":
        remove_background_worker(sys.argv[2], sys.argv[3])
    else:
        try:
            main()
        except (ValueError, RuntimeError, OSError, ImportError, subprocess.CalledProcessError) as error:
            LOG.error("%s", error)
            sys.exit(1)
