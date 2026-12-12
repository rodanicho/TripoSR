"""Check staged inference equivalence and streamed mesh coordinates without weights."""
import tempfile
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

import run_lowmem as runner

sys.path.insert(0, str(runner.UPSTREAM))
from tsr.models.transformer.transformer_1d import Transformer1D


def verify_backbone(folder):
    torch.manual_seed(42)
    config = OmegaConf.create({
        "backbone_cls": "tsr.models.transformer.transformer_1d.Transformer1D",
        "backbone": {"in_channels": 32, "num_attention_heads": 2,
                     "attention_head_dim": 16, "num_layers": 2,
                     "cross_attention_dim": 16},
    })
    model = Transformer1D(config.backbone).eval()
    checkpoint = folder / "tiny.ckpt"
    torch.save({f"backbone.{k}": v for k, v in model.state_dict().items()}, checkpoint)
    weights = runner.StagedWeights(checkpoint)
    tokens = torch.randn(1, 32, 768)
    encoded = torch.randn(1, 17, 16)
    with torch.inference_mode():
        expected = model(tokens, encoder_hidden_states=encoded)
        actual = runner.infer_backbone(config, weights, tokens, encoded)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        # Rebinding a meta block must also work for a later image/run.
        torch.testing.assert_close(runner.infer_backbone(config, weights, tokens, encoded), expected)
    print("PASS: mmap/staged/chunked transformer matches original forward.")


def verify_mesh(folder):
    # Exercise real streamed coordinates and scikit-image marching cubes with a known
    # off-center sphere. The offset catches swapped axes and reflected coordinates.
    import tsr.utils
    class SphereRenderer:
        def __init__(self, config):
            pass
        def eval(self):
            return self
        def set_chunk_size(self, size):
            pass
        def query_triplane(self, decoder, positions, scene):
            center = torch.tensor([0.17, -0.09, 0.05])
            density = (25.0 + 0.4 - torch.linalg.vector_norm(positions - center, dim=-1))[:, None]
            return {"density_act": density, "color": torch.full_like(positions, 0.7)}
    original_make, original_find = runner.make_module, tsr.utils.find_class
    runner.make_module = lambda *args: None
    tsr.utils.find_class = lambda *args: SphereRenderer
    try:
        cfg = OmegaConf.create({"decoder_cls": "test", "decoder": {},
                                "renderer_cls": "test", "renderer": {"radius": 0.87}})
        with torch.inference_mode():
            small = runner.extract_mesh(cfg, None, None, 32, 257)
            large = runner.extract_mesh(cfg, None, None, 32, 4096)
        np.testing.assert_allclose(small.vertices, large.vertices)
        np.testing.assert_array_equal(small.faces, large.faces)
        np.testing.assert_allclose(small.bounds.mean(axis=0), [0.17, -0.09, 0.05], atol=0.01)
        assert small.is_watertight and small.volume > 0, "Mesh must have outward-facing normals"
        target = folder / "sphere.glb"
        small.export(target)
        import trimesh
        loaded = trimesh.load(target, force="mesh")
        assert len(loaded.faces) == len(small.faces)
        assert len(loaded.visual.vertex_colors) == len(loaded.vertices)
        print("PASS: streamed density, axis order, outward normals, colors and GLB round trip.")
    finally:
        runner.make_module, tsr.utils.find_class = original_make, original_find


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:
        verify_backbone(Path(temp))
        verify_mesh(Path(temp))
