"""End-to-end CPU checks using a small synthetic network and the upstream renderer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from PIL import Image

import run_lowmem as reference
from tsr.utils import ImagePreprocessor
from tsr.models.nerf_renderer import TriplaneNeRFRenderer


def read_mesh(path):
    scene = trimesh.load(path, process=False)
    mesh, = scene.geometry.values()
    assert mesh.is_winding_consistent, 'Adjacent faces disagree on winding'
    assert np.isfinite(mesh.vertices).all()
    np.testing.assert_allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1, atol=2e-5)
    colors = mesh.visual.vertex_attributes['color']
    assert colors.shape == mesh.vertices.shape and (colors >= 0).all() and (colors <= 1).all()
    return mesh, colors


@torch.inference_mode()
def check_reconstruction(image, output, dump, work):
    """Compare an existing native --dump run against the unsliced PyTorch model."""
    from omegaconf import OmegaConf
    os.environ['HF_HUB_OFFLINE'] = '1'
    report = json.loads(output.with_suffix('.json').read_text())
    if report['fixture']:
        raise ValueError('Real reconstruction verification requires a pretrained bundle')
    args = SimpleNamespace(image=image, foreground_ratio=.85, background='keep', offline=True, model_dir=None)
    prepared = reference.prepare_image(args, work)
    config_path, weight_path = reference.model_files(args)
    cfg = OmegaConf.load(config_path)
    OmegaConf.resolve(cfg)
    pixels = ImagePreprocessor()([prepared], cfg.cond_image_size).permute(0, 3, 1, 2)
    actual = np.fromfile(dump / 'pixels.f32', '<f4').reshape(pixels.shape)
    np.testing.assert_allclose(actual, pixels.numpy(), atol=3e-5, rtol=0)
    weights = reference.StagedWeights(weight_path)
    scene = reference.infer_scene(cfg, weights, prepared)
    planes = np.fromfile(dump / 'planes.f32', '<f4').reshape(scene.shape)
    relative_error = np.linalg.norm(planes - scene.numpy()) / np.linalg.norm(scene.numpy())
    print(f'Triplanes: relative L2 error {relative_error:.6g}', flush=True)
    assert relative_error < 1e-3
    decoder = reference.make_module(cfg.decoder_cls, cfg.decoder, weights, 'decoder')
    renderer = TriplaneNeRFRenderer(cfg.renderer).eval()
    renderer.set_chunk_size(2048)
    n = report['resolution']
    density = np.fromfile(dump / 'density.f32', '<f4')
    assert len(density) == n**3 and np.isfinite(density).all()
    expected = np.empty_like(density)
    for start in range(0, len(density), 2048):
        ids = torch.arange(start, min(start + 2048, len(density)))
        xyz = torch.stack((ids // (n*n), (ids // n) % n, ids % n), dim=-1).float()
        xyz = xyz * (2 * cfg.renderer.radius / (n - 1)) - cfg.renderer.radius
        expected[start:start + len(ids)] = renderer.query_triplane(decoder, xyz, scene)['density_act'].flatten().numpy()
    intersection = np.count_nonzero((density >= 25) & (expected >= 25))
    union = np.count_nonzero((density >= 25) | (expected >= 25))
    print(f'Occupied voxels: {intersection}/{union} overlap')
    assert union and intersection / union > .995
    mesh, colors = read_mesh(output)
    assert len(mesh.faces) == report['faces'] and len(mesh.vertices) == report['vertices']
    predicted = renderer.query_triplane(decoder, torch.tensor(mesh.vertices, dtype=torch.float32), scene)
    difference = np.abs(colors - predicted['color'].numpy())
    print(f'Vertex colors: mean absolute error {difference.mean():.6g}, maximum {difference.max():.6g}')
    assert difference.mean() < .001 and difference.max() < .01
    print('PASS: pretrained reconstruction matches PyTorch preprocessing, planes, occupancy and colors')


def check(binary, bundle, work):
    cfg = dict(line.split('=', 1) for line in (bundle / 'manifest.txt').read_text().splitlines())
    if cfg['fixture'] != '1':
        raise ValueError('Expected an export_onnx.py --fixture bundle')
    sphere = work / 'sphere.glb'
    subprocess.run([binary, '--self-test', '--output', sphere], check=True)
    mesh, colors = read_mesh(sphere)
    assert mesh.is_volume and .24 < mesh.volume < .29
    np.testing.assert_allclose(mesh.centroid, [.17, -.09, .05], atol=.001)
    world = trimesh.load(sphere, force='mesh', process=False)
    np.testing.assert_allclose(world.centroid, [.17, .05, .09], atol=.001)
    np.testing.assert_allclose(colors, .7, atol=1e-6)

    def run(label, *args):
        folder = work / label
        output = folder / 'mesh.glb'
        subprocess.run([binary, '--model-dir', bundle, '--resolution', '32', '--chunk-size', '997',
                        '--dump', folder, '--output', output, *args], check=True)
        report = json.loads(output.with_suffix('.json').read_text())
        assert report['fixture'] and report['vertices'] and report['faces']
        return folder

    folder = run('tensor', '--tensor', bundle / 'reference_pixels.f32')
    names = ['pixels', 'context', 'hidden_in', 'planes', 'density']
    names.extend(f'hidden_{i:02d}' for i in range(int(cfg['blocks'])))
    for name in names:
        actual = np.fromfile(folder / f'{name}.f32', '<f4')
        expected = np.fromfile(bundle / f'reference_{name}.f32', '<f4')
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=3e-5, err_msg=name)
        print(f'{name}: max absolute error {np.max(np.abs(actual - expected)):.3g}')

    mesh, colors = read_mesh(folder / 'mesh.glb')
    planes = torch.from_numpy(np.fromfile(bundle / 'reference_planes.f32', '<f4')).view(
        3, int(cfg['plane_channels']), int(cfg['plane_size']), int(cfg['plane_size']))
    renderer = TriplaneNeRFRenderer({'radius': float(cfg['radius']), 'density_activation': 'exp'})
    renderer.set_chunk_size(257)
    def decode(x):
        return {'density': x[:, :1], 'features': x[:, :3]}
    predicted = renderer.query_triplane(decode, torch.tensor(mesh.vertices, dtype=torch.float32), planes)
    np.testing.assert_allclose(colors, predicted['color'].numpy(), atol=2e-5)

    # Exercise transparency, cropping, compositing, antialiased reduction and enlargement.
    small = work / 'small.png'
    rgba = np.random.default_rng(7).integers(0, 256, (19, 23, 4), dtype=np.uint8)
    rgba[:2, :, 3] = 0
    Image.fromarray(rgba).save(small)
    for image in (reference.ROOT / 'examples/chair.png', small):
        folder = run(image.stem, image)
        prepared = reference.prepare_image(SimpleNamespace(image=image, foreground_ratio=.85), folder)
        pixels = ImagePreprocessor()([prepared], int(cfg['image_size'])).permute(0, 3, 1, 2)
        actual = np.fromfile(folder / 'pixels.f32', '<f4').reshape(pixels.shape)
        np.testing.assert_allclose(actual, pixels.numpy(), rtol=0, atol=3e-6)
    print('PASS: native stages, density, colors, winding, GLB and image preprocessing (synthetic weights)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=reference.ROOT / 'native/bin/lowmem.exe')
    parser.add_argument('--model-dir', type=Path, default=reference.ROOT / 'models/onnx-fixture')
    parser.add_argument('--real', nargs=3, type=Path, metavar=('IMAGE', 'GLB', 'DUMP'),
                        help='Check a completed official-model run made with --dump.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp, torch.inference_mode():
        if args.real:
            check_reconstruction(*args.real, Path(temp))
        else:
            check(args.binary.resolve(), args.model_dir.resolve(), Path(temp))
