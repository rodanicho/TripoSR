"""Export TripoSR as independently loadable ONNX stages, checking each against PyTorch."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import run_lowmem as reference

LOG = logging.getLogger("export")


class SlicedAttention:
    """Bound intermediate attention matrices without changing the attention function."""
    def __init__(self, chunk):
        self.chunk = chunk

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None):
        if attention_mask is not None or attn.group_norm is not None or attn.norm_cross:
            raise ValueError("This exporter supports the official TripoSR attention configuration.")
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        b, n, _ = hidden_states.shape
        q = attn.to_q(hidden_states).reshape(b, n, attn.heads, -1).transpose(1, 2)
        k = attn.to_k(context).reshape(b, context.shape[1], attn.heads, -1).transpose(1, 2)
        v = attn.to_v(context).reshape(b, context.shape[1], attn.heads, -1).transpose(1, 2)
        pieces = [F.scaled_dot_product_attention(q[:, :, i:i + self.chunk], k, v)
                  for i in range(0, int(n), self.chunk)]
        out = torch.cat(pieces, dim=2).transpose(1, 2).reshape(b, n, -1)
        return attn.to_out[1](attn.to_out[0](out))


def slice_dino_attention(module, chunk):
    from transformers.models.vit.modeling_vit import ViTSelfAttention
    import types

    def forward(self, hidden_states, head_mask=None, output_attentions=False):
        if output_attentions or head_mask is not None:
            raise ValueError("DINO attention export requires no attention maps or head mask.")
        q = self.transpose_for_scores(self.query(hidden_states))
        k = self.transpose_for_scores(self.key(hidden_states))
        v = self.transpose_for_scores(self.value(hidden_states))
        pieces = [F.scaled_dot_product_attention(q[:, :, i:i + chunk], k, v)
                  for i in range(0, int(q.shape[2]), chunk)]
        out = torch.cat(pieces, 2).permute(0, 2, 1, 3).contiguous()
        return (out.reshape(out.shape[0], out.shape[1], self.all_head_size),)

    for child in module.modules():
        if isinstance(child, ViTSelfAttention):
            child.forward = types.MethodType(forward, child)


class ImageEmbedding(nn.Module):
    """Precompute ViT's fixed-size bicubic positional encoding in PyTorch."""
    def __init__(self, model, mean, std, size):
        super().__init__()
        embeddings = model.embeddings
        self.projection = embeddings.patch_embeddings.projection
        self.cls = embeddings.cls_token
        self.register_buffer("mean", mean.reshape(1, 3, 1, 1))
        self.register_buffer("std", std.reshape(1, 3, 1, 1))
        with torch.no_grad():
            length = 1 + (size // model.config.patch_size) ** 2
            shape = torch.empty(1, length, model.config.hidden_size, device="meta")
            self.register_buffer("position", embeddings.interpolate_pos_encoding(shape, size, size))

    def forward(self, pixels):
        patches = self.projection((pixels - self.mean) / self.std).flatten(2).transpose(1, 2)
        return torch.cat((self.cls, patches), dim=1) + self.position


class ImageBlock(nn.Module):
    def __init__(self, layer, norm):
        super().__init__()
        self.layer, self.norm = layer, norm

    def forward(self, hidden):
        return self.norm(self.layer(hidden)[0])


class InputStage(nn.Module):
    def __init__(self, norm, projection):
        super().__init__()
        self.norm, self.projection = norm, projection

    def forward(self, tokens):
        return self.projection(self.norm(tokens).transpose(1, 2))


class BlockStage(nn.Module):
    def __init__(self, block, chunk):
        super().__init__()
        self.block, self.chunk = block, chunk

    def forward(self, hidden, context):
        # Keep feed-forward slices in graph order, including a short final slice.
        hidden = hidden + self.block.attn1(self.block.norm1(hidden))
        hidden = hidden + self.block.attn2(self.block.norm2(hidden), encoder_hidden_states=context)
        normalized = self.block.norm3(hidden)
        ff = torch.cat([self.block.ff(normalized[:, i:i + self.chunk])
                        for i in range(0, int(hidden.shape[1]), self.chunk)], dim=1)
        return hidden + ff


class OutputStage(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.projection = projection

    def forward(self, hidden, residual):
        return self.projection(hidden).transpose(1, 2) + residual


class PlanesStage(nn.Module):
    def __init__(self, post, plane_size):
        super().__init__()
        self.post, self.plane_size = post, plane_size

    def forward(self, tokens):
        planes = tokens.reshape(1, tokens.shape[1], 3, self.plane_size, self.plane_size)
        return self.post(planes.permute(0, 2, 1, 3, 4))[0]


class FixtureDecoder(nn.Module):
    def forward(self, features):
        return torch.cat((4.8 - 40 * features.square().mean(dim=1, keepdim=True),
                          features[:, :3]), dim=1)


def ort_options(threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def export_stage(module, inputs, names, path, threads, dynamic=False, resume=False):
    import onnx
    import onnxruntime as ort
    LOG.info("%s %s", "Rechecking" if resume else "Exporting and checking", path.name)
    module.eval()
    target = path if resume else path.with_suffix(".onnx.part")
    with torch.inference_mode():
        result = module(*inputs).detach()
        expected = result.numpy()
        if not resume:
            torch.onnx.export(module, inputs, str(target), input_names=names, output_names=["output"],
                              opset_version=17, dynamo=False, do_constant_folding=True,
                              dynamic_axes={names[0]: {0: "points"}, "output": {0: "points"}} if dynamic else None)
    onnx.checker.check_model(str(target))
    session = ort.InferenceSession(str(target), sess_options=ort_options(threads),
                                   providers=["CPUExecutionProvider"])
    actual = session.run(None, {name: value.detach().numpy() for name, value in zip(names, inputs)})[0]
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"Nonfinite stage output: {path.name}")
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4,
                               err_msg=f"ONNX differs from PyTorch: {path.name}")
    if dynamic:
        shorter = (inputs[0][:7],)
        with torch.inference_mode():
            expected_short = module(*shorter).numpy()
        np.testing.assert_allclose(session.run(None, {names[0]: shorter[0].numpy()})[0],
                                   expected_short, rtol=3e-4, atol=3e-4)
    error = float(np.max(np.abs(actual - expected)))
    del session
    gc.collect()
    if not resume:
        target.replace(path)
    return result, error


def export_bundle(args):
    from omegaconf import OmegaConf
    from tsr.utils import find_class
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.txt").exists():
        raise ValueError("Output already contains a complete bundle. Choose a new --output-dir.")
    torch.manual_seed(7)
    if args.fixture:
        cfg = OmegaConf.create({
            "cond_image_size": 32,
            "tokenizer_cls": "tsr.models.tokenizers.triplane.Triplane1DTokenizer",
            "tokenizer": {"plane_size": 4, "num_channels": 32},
            "backbone_cls": "tsr.models.transformer.transformer_1d.Transformer1D",
            "backbone": {"in_channels": 32, "num_attention_heads": 2, "attention_head_dim": 16,
                         "num_layers": 2, "cross_attention_dim": 16},
            "post_processor_cls": "tsr.models.network_utils.TriplaneUpsampleNetwork",
            "post_processor": {"in_channels": 32, "out_channels": 4},
            "renderer_cls": "tsr.models.nerf_renderer.TriplaneNeRFRenderer",
            "renderer": {"radius": 0.87, "feature_reduction": "concat",
                         "density_activation": "exp", "density_bias": -1.0},
        })
        from transformers import ViTConfig, ViTModel
        vit = ViTModel(ViTConfig(image_size=16, patch_size=8, hidden_size=16, num_hidden_layers=2,
                                 num_attention_heads=2, intermediate_size=32)).eval()
        mean, std = torch.tensor([.485, .456, .406]), torch.tensor([.229, .224, .225])
        tokenizer = find_class(cfg.tokenizer_cls)(cfg.tokenizer).eval()
        backbone = find_class(cfg.backbone_cls)(cfg.backbone).eval()
        post = find_class(cfg.post_processor_cls)(cfg.post_processor).eval()
        decoder = FixtureDecoder().eval()
        weights = None
    else:
        config_path, weight_path = reference.model_files(args)
        cfg = OmegaConf.load(config_path)
        OmegaConf.resolve(cfg)
        weights = reference.StagedWeights(weight_path)
        image_tokenizer = reference.make_module(cfg.image_tokenizer_cls, cfg.image_tokenizer, weights, "image_tokenizer")
        vit, mean, std = image_tokenizer.model, image_tokenizer.image_mean, image_tokenizer.image_std
        tokenizer = reference.make_module(cfg.tokenizer_cls, cfg.tokenizer, weights, "tokenizer")
        with torch.device("meta"):
            backbone = find_class(cfg.backbone_cls)(cfg.backbone)
        post = decoder = None

    if (cfg.renderer.feature_reduction != 'concat' or cfg.renderer.density_activation != 'exp'
            or cfg.renderer.get('color_activation', 'sigmoid') != 'sigmoid'):
        raise ValueError('Unsupported renderer configuration')
    pixels = torch.linspace(0, 1, 3 * cfg.cond_image_size ** 2).reshape(1, 3, cfg.cond_image_size, cfg.cond_image_size)
    errors = {}
    progress = output / 'export-progress.json'
    signature = [hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), args.fixture,
                 args.attention_chunk, args.ff_chunk, torch.__version__]
    if not args.fixture:
        signature.extend([str(weight_path.resolve()), weight_path.stat().st_mtime_ns, config_path.read_text()])
    previous = json.loads(progress.read_text()) if progress.exists() else {}
    completed = previous.get('completed', {}) if previous.get('signature') == signature else {}

    def checked(name, module, inputs, names, dynamic=False):
        path = output / f'{name}.onnx'
        resume = path.exists() and completed.get(name) == path.stat().st_size
        value, errors[name] = export_stage(module, inputs, names, path, args.threads, dynamic, resume)
        completed[name] = path.stat().st_size
        temp = progress.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(signature=signature, completed=completed)))
        temp.replace(progress)
        return value

    image_blocks = len(vit.encoder.layer)
    if args.fixture:
        with torch.inference_mode():
            original_context = vit((pixels - mean[:, None, None]) / std[:, None, None],
                                   interpolate_pos_encoding=True).last_hidden_state
    slice_dino_attention(vit, args.attention_chunk)
    embedding = ImageEmbedding(vit, mean, std, cfg.cond_image_size)
    context = checked('image_encoder', embedding, (pixels,), ['pixels'])
    del embedding
    for i, layer in enumerate(vit.encoder.layer):
        norm = vit.layernorm if i == image_blocks - 1 else nn.Identity()
        context = checked(f'image_block_{i:02d}', ImageBlock(layer, norm), (context,), ['hidden'])
        layer.to('meta')
    context_tokens = int(context.shape[1])
    del vit, layer, norm
    with torch.inference_mode():
        tokens = tokenizer(1).contiguous()
    tokens.numpy().astype("<f4", copy=False).tofile(output / "tokens.f32")
    if args.fixture:
        torch.testing.assert_close(context, original_context, atol=1e-5, rtol=1e-5)
        with torch.inference_mode():
            original_tokens = backbone(tokens, encoder_hidden_states=original_context)
        pixels.numpy().tofile(output / "reference_pixels.f32")
        original_context.numpy().tofile(output / "reference_context.f32")
    del tokenizer
    if not args.fixture:
        del image_tokenizer
        weights.bind(backbone.norm, "backbone.norm")
        weights.bind(backbone.proj_in, "backbone.proj_in")
    gc.collect()
    stage = InputStage(backbone.norm, backbone.proj_in)
    hidden = checked('backbone_in', stage, (tokens,), ['tokens'])
    if args.fixture:
        hidden.numpy().tofile(output / "reference_hidden_in.f32")
    del stage
    if not args.fixture:
        backbone.norm.to("meta")
        backbone.proj_in.to("meta")
    for i, block in enumerate(backbone.transformer_blocks):
        if weights is not None:
            weights.bind(block, f"backbone.transformer_blocks.{i}")
        block.attn1.set_processor(SlicedAttention(args.attention_chunk))
        block.attn2.set_processor(SlicedAttention(args.attention_chunk))
        stage = BlockStage(block, args.ff_chunk).eval()
        name = f"block_{i:02d}"
        hidden = checked(name, stage, (hidden, context), ['hidden', 'context'])
        if args.fixture:
            hidden.numpy().tofile(output / f"reference_hidden_{i:02d}.f32")
        else:
            block.to("meta")
        del stage
        gc.collect()
    if weights is not None:
        weights.bind(backbone.proj_out, "backbone.proj_out")
    stage = OutputStage(backbone.proj_out)
    tokens = checked('backbone_out', stage, (hidden, tokens), ['hidden', 'residual'])
    if args.fixture:
        torch.testing.assert_close(tokens, original_tokens, atol=1e-5, rtol=1e-5)
    del stage, backbone, hidden, context
    if weights is not None:
        post = reference.make_module(cfg.post_processor_cls, cfg.post_processor, weights, "post_processor")
        decoder = reference.make_module(cfg.decoder_cls, cfg.decoder, weights, "decoder").layers
    stage = PlanesStage(post, cfg.tokenizer.plane_size)
    planes = checked('triplanes', stage, (tokens,), ['tokens'])
    if args.fixture:
        planes.numpy().tofile(output / "reference_planes.f32")
    features = torch.randn(31, int(cfg.post_processor.out_channels) * 3)
    checked('decoder', decoder, (features,), ['features'], dynamic=True)
    manifest = {
        "format_version": 1, "fixture": int(args.fixture), "precision": "float32",
        "image_size": int(cfg.cond_image_size), "channels": int(cfg.tokenizer.num_channels),
        "tokens": 3 * int(cfg.tokenizer.plane_size) ** 2,
        "blocks": int(cfg.backbone.num_layers), "context_tokens": context_tokens, "image_blocks": image_blocks,
        "context_channels": int(cfg.backbone.cross_attention_dim),
        "plane_channels": int(cfg.post_processor.out_channels),
        "plane_size": int(cfg.tokenizer.plane_size) * 2,
        "radius": float(cfg.renderer.radius), "density_bias": float(cfg.renderer.density_bias),
        "density_threshold": 25.0,
    }
    if args.fixture:
        renderer = find_class(cfg.renderer_cls)(cfg.renderer).eval()
        renderer.set_chunk_size(1024)
        axis = torch.linspace(-manifest["radius"], manifest["radius"], 32)
        positions = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        class DecoderAdapter(nn.Module):
            def forward(self, x):
                raw = decoder(x)
                return {"density": raw[:, :1], "features": raw[:, 1:]}
        with torch.inference_mode():
            density = renderer.query_triplane(DecoderAdapter(), positions, planes)["density_act"].numpy()
        density.tofile(output / "reference_density.f32")
        manifest["density_threshold"] = float(np.median(density))
    (output / "validation.json").write_text(json.dumps({"max_absolute_errors": errors,
        "model_revision": reference.MODEL_REVISION if not args.fixture else "random-test-fixture"}, indent=2), encoding="utf-8")
    # Publish the manifest only after all model files have passed numerical checks.
    temporary = output / 'manifest.tmp'
    temporary.write_text("".join(f"{k}={v}\n" for k, v in manifest.items()), encoding="utf-8")
    temporary.replace(output / 'manifest.txt')
    progress.unlink(missing_ok=True)
    LOG.info("Complete, checked ONNX bundle: %s", output)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--fixture", action="store_true", help="Export a small random test network, not TripoSR weights.")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--attention-chunk", type=int, default=128)
    p.add_argument("--ff-chunk", type=int, default=256)
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = reference.ROOT / ('models/onnx-fixture' if args.fixture else 'models/onnx-fp32')
    if min(args.threads, args.attention_chunk, args.ff_chunk) < 1:
        p.error("Threads and chunk sizes must be positive.")
    if args.offline:
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from filelock import FileLock
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / 'export.lock'), timeout=0):
        export_bundle(args)


if __name__ == "__main__":
    main()
