"""mylattice.ml: torch simulator parity, parameter codec, artifacts, preprocessing, IO, training smoke test."""
import math
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

import cases  # noqa: E402
from mylattice import Lattice2D, MultiLattice  # noqa: E402
from mylattice.spectral import HarmonicStructure, synthesize  # noqa: E402
from mylattice.ml.config import MLConfig  # noqa: E402
from mylattice.ml.generator import SyntheticGenerator  # noqa: E402
from mylattice.ml.params import ParameterSpace  # noqa: E402
from mylattice.ml.preprocess import FFTFeatures, level  # noqa: E402
from mylattice.ml.torch_spectral import Grid, TorchSpectrum  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NIBR2_CONFIG = os.path.join(ROOT, "examples", "ml", "nibr2_hopg", "nibr2_hopg_stripe_o3.yaml")
T = lambda v: torch.tensor(np.asarray(v), dtype=torch.float64)  # noqa: E731


def small_config(tmp_path, pixels=48, **train):
    raw = yaml.safe_load(open(NIBR2_CONFIG))
    raw["image"].update(pixels=pixels, pixel_size=0.5)
    raw["model"] = {"preset": "tiny", "dropout": 0.0}
    raw["train"].update(steps=30, batch_size=4, warmup_steps=5, log_every=10, checkpoint_every=30,
                        val={"n": 8, "every": 30, "seed": 5},
                        loss={"beta": 0.5, "mse_warmup_steps": 10, "aux_weight": 0.1}, **train)
    raw["storage"] = {"root": str(tmp_path), "max_gb": 1, "max_files": 50}
    raw["output"] = "runs/test"
    return MLConfig(raw)


@pytest.mark.parametrize("types,a,b", [(["honeycomb", "triangular", "stripe"], [2.456, 3.42, 27.7], None),
                                       (["rectangular", "triangular"], [4.33, 3.42], [4.54, 3.42])])
def test_torch_simulator_matches_numpy_engine(types, a, b):
    rng = np.random.default_rng(0)
    B, L = 3, len(types)
    a = np.array([a] * B) * (1 + 0.03 * rng.standard_normal((B, L)))
    b = np.array([b] * B) * (1 + 0.03 * rng.standard_normal((B, L))) if b else a
    alpha = rng.uniform(0, 90, (B, L))
    A = rng.uniform(0.2, 1.0, (B, L))
    s = np.c_[np.ones(B), rng.uniform(0.1, 1, (B, 2))]
    c = np.c_[np.zeros(B), rng.uniform(0.5, 4, (B, 2))]
    frac, z = rng.random((B, L, 2)), rng.uniform(0, 3, B)
    drift = rng.uniform(-0.04, 0.04, (B, 2))
    templates = [Lattice2D(t, a=3.0, b=3.3, alpha=0.0) if t == "rectangular" else Lattice2D(t, a=3.0) for t in types]
    ts = TorchSpectrum(HarmonicStructure.from_lattices(templates, 3), types)
    grid = Grid.from_mylattice(40, 30.0)
    M = ParameterSpace.warp_matrix(T(drift))
    params = dict(recip=ts.reciprocal(T(a), T(b), T(alpha)), amps=T(A), s=T(s), c=T(c), frac=T(frac), z=T(z), warp=M)
    img64 = ts(params, grid, normalize=None, out_dtype=torch.float64).numpy()
    img32 = ts(params, grid, normalize=None, out_dtype=torch.float32).numpy()
    x = np.linspace(-15, 15, 40)
    for i in range(B):
        lattices = [Lattice2D(t, a=a[i, l], b=b[i, l], alpha=alpha[i, l]) for l, t in enumerate(types)]
        sp = MultiLattice(lattices, list(A[i])).compute_spectrum(order=3, self_factors=list(s[i]),
                                                                 cross_factors=list(c[i]), vacuum_decay=True,
                                                                 z_tip=z[i], kappa=ts.kappa, frac_shifts=frac[i])
        q_app = sp.q @ M[i].numpy()                     # scan drift: q -> M^T q
        ref = synthesize(q_app, sp.coef, x, x, half=sp.half, is_dc=sp.is_dc)
        span = np.ptp(ref)
        assert np.max(np.abs(img64[i] - ref)) / span < 1e-10
        assert np.max(np.abs(img32[i] - ref)) / span < 1e-5


def test_gauge_invariance_of_standardized_images():
    lattices, intensity = cases.nibr2_lattices()
    ts = TorchSpectrum(MultiLattice(lattices, intensity).harmonic_structure(3), ["honeycomb", "triangular", "stripe"])
    a, alpha = T([[2.456, 3.42, 27.7]]), T([[11.5, 6.5, 63.5]])
    recip = ts.reciprocal(a, a, alpha)
    s, c, A = T([[1.0, 0.8, 0.4]]), T([[0.0, 5.0, 2.0]]), T([intensity])
    lam = 2.7
    scale = T([[1.0, lam ** -1, lam ** -2]])
    img = ts(dict(recip=recip, amps=A, s=s, c=c), Grid(32, 0.6), out_dtype=torch.float64)
    img_l = ts(dict(recip=recip, amps=lam * A, s=s * scale, c=c * scale), Grid(32, 0.6), out_dtype=torch.float64)
    assert torch.max(torch.abs(img - img_l)) < 1e-10


def test_parameter_codec_round_trip_and_canonicalization(tmp_path):
    config = small_config(tmp_path)
    ps = ParameterSpace(config.system, drift_max=0.05)
    p = ps.sample(64, torch.Generator().manual_seed(0))
    t = ps.encode(p)
    vec = torch.stack([torch.cos(t["angle"]), torch.sin(t["angle"])], dim=-1)
    q = ps.decode(t["scalar"], torch.full_like(t["scalar"], -5.0), vec, torch.full(t["angle"].shape, 50.0), t["aux"])["params"]
    for key in ("a", "A", "s", "c", "z", "drift"):
        assert torch.allclose(q[key], p[key], atol=1e-10)
    periods = T([60.0, 60.0, 180.0])
    d = torch.remainder(q["alpha"] - p["alpha"] + periods / 2, periods) - periods / 2
    assert torch.max(d.abs()) < 1e-9
    # rectangular lattices: a <= b after canonicalization (swap rotates by 90 degrees)
    raw = dict(config.raw)
    raw["system"] = {"order": 2, "reference": "R", "lattices": [
        {"name": "R", "type": "rectangular", "a": {"uniform": [4.0, 5.0]}, "b": {"uniform": [4.0, 5.0]},
         "angle": {"uniform": [0, 180]}, "amplitude": {"fixed": 1.0}}]}
    ps_rect = ParameterSpace(MLConfig(raw).system)
    pr = ps_rect.sample(200, torch.Generator().manual_seed(1))
    assert torch.all(pr["a"][:, 0] <= pr["b"][:, 0])


def test_artifacts_are_deterministic_and_leveling_removes_line_offsets(tmp_path):
    config = small_config(tmp_path)
    gen = SyntheticGenerator(config)
    p = gen.pspace.sample(4, torch.Generator().manual_seed(0))
    one, _ = gen.render(p, torch.Generator().manual_seed(7))
    two, _ = gen.render(p, torch.Generator().manual_seed(7))
    assert torch.equal(one, two)
    img = torch.randn(2, 48, 48) * 0.01
    offsets = torch.randn(2, 48, 1) * 5
    leveled = level(img + offsets, plane_order=1, line_level="median", fast_axis="x")
    assert leveled.abs().max() < 0.1


def test_fft_features_put_a_cosine_at_its_wavevector():
    grid = Grid(64, 0.5)
    feats = FFTFeatures(grid, window="circular", pad=2, kmin=0.1, kmax=4.0)
    x = grid.coords()
    k = torch.tensor([1.3, -0.7], dtype=torch.float64)
    img = torch.cos(k[0] * x[None, :] + k[1] * x[:, None])[None].float()
    mag = feats.magnitude(img)[0]
    i, j = np.unravel_index(int(torch.argmax(mag)), mag.shape)
    assert abs(feats.kx[j] - 1.3) < 0.06 and abs(feats.ky[i] + 0.7) < 0.06


def test_png_import_inverts_colormap_and_detects_scale_bar(tmp_path):
    import matplotlib
    from PIL import Image
    from mylattice.ml.io import load_image
    yy, xx = np.mgrid[0:120, 0:120]
    height = np.cos(0.31 * xx + 0.12 * yy) + 0.3 * np.cos(0.05 * yy)
    norm = (height - height.min()) / np.ptp(height)
    rgb = (matplotlib.colormaps["Blues_r"](norm)[..., :3] * 255).astype(np.uint8)
    rgb[112:115, 70:110] = 255                                   # 40 px white scale bar
    path = tmp_path / "scan.png"
    Image.fromarray(rgb).save(path)
    for colormap in ("Blues_r", "arclength"):
        image = load_image(str(path), scale_bar_length=20.0, colormap=colormap, crop={"rows": [0, 100]})
        assert image.dx == pytest.approx(0.5)
        expected = norm[:100][::-1]                                # row flip: y upward
        assert np.corrcoef(image.data.ravel(), expected.ravel())[0, 1] > 0.995


def test_training_smoke(tmp_path):
    from mylattice.ml.train import load_model, train
    config = small_config(tmp_path)
    out = train(config, device="cpu", log=lambda m: None)
    assert sorted(os.listdir(out)) == ["best.pt", "config.yaml", "last.pt", "metrics.csv"]
    model, cfg, gen, state = load_model(os.path.join(out, "best.pt"))
    batch = gen.batch(2, torch.Generator().manual_seed(0))
    with torch.no_grad():
        prediction = model(batch["real"], batch["fft"])
    assert torch.isfinite(prediction["mu"]).all() and prediction["angle"].shape == (2, 4, 2)


def test_superstructure_ties(tmp_path):
    """A 3x3 CDW tied to NbSe2 follows its parent in sampling, decoding and refinement."""
    from mylattice.ml.refine import FitVariables
    raw = yaml.safe_load(open(NIBR2_CONFIG))
    raw["system"] = {"order": 2, "reference": "NbSe2", "lattices": [
        {"name": "SnTe", "material": "SnTe", "a": {"rel": 0.1}, "b": {"rel": 0.1},
         "angle": {"relative_to": "NbSe2", "uniform": [-90, 90]}, "amplitude": {"log_uniform": [0.1, 10]}},
        {"name": "NbSe2", "material": "NbSe2", "a": {"rel": 0.1}, "angle": {"uniform": [0, 60]},
         "amplitude": {"fixed": 1.0}},
        {"name": "CDW", "tie": {"to": "NbSe2", "superstructure": "3x3"}, "amplitude": {"log_uniform": [0.01, 1]}}]}
    config = MLConfig(raw)
    ps = ParameterSpace(config.system)
    assert "a.CDW" not in ps.scalar_names and "A.CDW" in ps.scalar_names
    assert all("CDW" not in name for name in ps.angle_names)
    p = ps.sample(16, torch.Generator().manual_seed(0))
    assert torch.allclose(p["a"][:, 2], 3 * p["a"][:, 1]) and torch.allclose(p["alpha"][:, 2], p["alpha"][:, 1])
    t = ps.encode(p)
    vec = torch.stack([torch.cos(t["angle"]), torch.sin(t["angle"])], dim=-1)
    q = ps.decode(t["scalar"], torch.full_like(t["scalar"], -5.0), vec, torch.full(t["angle"].shape, 50.0))["params"]
    assert torch.allclose(q["a"][:, 2], 3 * q["a"][:, 1])
    variables = FitVariables(ps, {k: v[:1] for k, v in p.items()})
    with torch.no_grad():
        variables.u["loga"][1] += 1.0                       # move the parent: the CDW follows
    fit = variables.physical()
    assert torch.allclose(fit["a"][0, 2], 3 * fit["a"][0, 1])
    gen = SyntheticGenerator(config)                        # commensurate keys: Hermitian structure
    assert gen.structure.hermitian


def test_svg_image_extraction(tmp_path):
    import base64
    import io as stdio
    from PIL import Image
    from mylattice.ml.io import extract_svg_images
    buffer = stdio.BytesIO()
    Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    svg = tmp_path / "fig.svg"
    svg.write_text(f'<svg><image xlink:href="data:image/png;base64,{data[:40]}\n{data[40:]}"/>'
                   f'<image href="data:image/png;base64,AAAA"/></svg>')
    out = extract_svg_images(str(svg), str(tmp_path / "out"))
    assert len(out) == 1 and out[0][1:] == (8, 8)
