"""
mylattice command line.

    mylattice materials                                   list the materials of the database
    mylattice init my_system.yaml --layer graphite --layer NiBr2     write a commented system file to edit
    mylattice simulate my_system.yaml                     simulated image, FFT, table of harmonics
    mylattice harmonics my_system.yaml                    print the Fourier peaks of the model
    mylattice peaks scan.sxm                              peaks of a measured image -> lattice constants, angles
    mylattice search my_system.yaml scan.sxm --layer HOPG orientation of a lattice seen only through the moire
    mylattice compare my_system.yaml scan.sxm             identify the peaks of a measured image
    mylattice fit my_system.yaml scan.sxm                 refine the parameters against the image (needs PyTorch)

Run `mylattice <command> --help` for the options of every command.
"""
import argparse
import os
import sys

import numpy as np

TEMPLATE_HEAD = """\
# mylattice system file: the primary lattices of your heterostructure and the parameters of the model.
# Edit the values, then run
#     mylattice simulate {path}                  (simulated image, FFT and table of harmonics)
#     mylattice compare {path} <your image>      (which measured peaks are moire / high-order harmonics)
# Lengths in Angstrom, angles in degrees (counterclockwise from the x axis of the image).
# Full reference: docs/system_file.md
name: {name}

layers:
"""

TEMPLATE_LAYER = """\
  - name: {name}
    {source}
    angle: {angle}          # orientation of the lattice in the image
    amplitude: {amplitude}       # how strongly it shows up in the image (relative to the others)
"""

TEMPLATE_TAIL = """\
  # A stripe order or unidirectional CDW:
  # - name: stripe
  #   type: stripe
  #   a: 27.0            # period
  #   angle: 60.0        # direction of its wavevector
  #   amplitude: 0.2
  # A commensurate CDW of another layer (2x2, 3x3, 4x4, sqrt3, sqrt7, sqrt13):
  # - name: CDW
  #   superstructure_of: TaSe2-1T
  #   kind: sqrt13
  #   amplitude: 1.0

model:
  order: 3          # highest order of the products of the lattices (3 for most moire patterns, 4-5 for weak satellites)
  beta: 1.0         # nonlinearity: weight of order n is beta^(n-1)/n!  (stronger higher orders for larger beta)
  gamma: 1.0        # coupling: weight of the cross (moire) terms; 1 = common response, >1 enhanced, 0 = no moire
  z: 2.0            # effective tip-sample distance of the vacuum decay (Angstrom); 0 = off
  work_function: 4.5

image:              # field of view of `simulate` (`compare` and `fit` use the measured image)
  size: {size}         # Angstrom
  pixels: 256
"""


def cmd_materials(args):
    from .materials import ALIASES, MATERIALS, SUPERSTRUCTURES
    print(f"{'name':18s} {'phase':6s} {'type':12s} {'a (A)':>7s} {'b (A)':>7s}  notes")
    for name, e in sorted(MATERIALS.items(), key=lambda kv: kv[0].lower()):
        notes = "; ".join(v for v in (e.get("cdw") and f"CDW {e['cdw']}", e.get("note")) if v)
        b = f"{e['b']:7.3f}" if "b" in e else " " * 7
        print(f"{name:18s} {e.get('phase', ''):6s} {e['lattice_type']:12s} {e['a']:7.3f} {b}  {notes}")
    print("\nphase: polytype of the layer: 1H trigonal prismatic (layers of 2H/3R crystals), 1T octahedral, 1T'/Td "
          "distorted octahedral.")
    short = sorted(a for a in ALIASES if "-" not in a)
    print("Also accepted: the bulk names (e.g. TaS2-2H = TaS2-1H) and the compounds alone for their common phase: "
          + ", ".join(f"{a} = {ALIASES[a]}" for a in short) + ".")
    print("\nsuperstructures (superstructure_of + kind): " + ", ".join(SUPERSTRUCTURES))
    print("Nominal values from the literature: adjust `a` to your measurement (scanner calibration, strain).")


def cmd_init(args):
    from .materials import get_material
    if os.path.exists(args.path) and not args.force:
        sys.exit(f"{args.path} exists; use --force to overwrite it")
    if not args.layer:
        sys.exit("give at least one --layer (a material of `mylattice materials`, e.g. --layer graphite)")
    text = TEMPLATE_HEAD.format(path=args.path, name=args.name or os.path.splitext(os.path.basename(args.path))[0])
    for k, spec in enumerate(args.layer):
        spec, _, sup = spec.partition(":")                  # e.g. "HOPG=graphite", "NbSe2", "TaSe2-1T:sqrt13"
        label, _, material = spec.rpartition("=")
        try:
            entry = get_material(material)
        except KeyError as err:
            sys.exit(f"error: {err.args[0]}")
        label = label or entry["name"]
        source = (f"material: {entry['name']}   # {entry['lattice_type']}, a = {entry['a']} A (database); "
                  f"add a: <value> to override")
        text += TEMPLATE_LAYER.format(name=label, source=source, angle=0.0, amplitude=1.0 if k == 0 else 0.5)
        if sup:
            text += (f"  - name: CDW_{label}\n    superstructure_of: {label}\n    kind: {sup}\n"
                     f"    amplitude: 1.0\n")
    text += TEMPLATE_TAIL.format(size=args.size)
    with open(args.path, "w") as f:
        f.write(text)
    print(f"wrote {args.path}: edit the angles, amplitudes and lattice constants, then `mylattice simulate {args.path}`")


def _load_system(path):
    from .heterostructure import Heterostructure
    if not path.lower().endswith((".yaml", ".yml", ".json")):
        sys.exit(f"error: {path} is not a system file (.yaml or .json). The system file comes first, the image "
                 f"second: mylattice compare my_system.yaml scan.sxm")
    if not os.path.exists(path):
        sys.exit(f"error: no such file: {path}")
    try:
        return Heterostructure.from_file(path)
    except Exception as err:                                  # YAML syntax, unknown keys, numbers, ...
        sys.exit(f"error in {path}: {err}")


def cmd_simulate(args):
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    system = _load_system(args.system)
    settings = getattr(system, "image_settings", {})
    size = args.size or settings.get("size", 100.0)
    pixels = args.pixels or settings.get("pixels", 256)
    print(system.summary())
    sim = system.simulate(size=size, pixels=pixels)
    out = args.out or os.path.splitext(os.path.basename(args.system))[0] + "_simulation"
    sim.save(out, min_amplitude=args.min_amplitude, figure=False)
    sim.plot(kmax=args.kmax, min_amplitude=max(args.min_amplitude, 0.01), path=os.path.join(out, "simulation.png"))
    print()
    print(sim.harmonics(min_amplitude=args.min_amplitude).to_text(args.n))
    print(f"\nresults in {out}/: simulation.png, simulation_image.txt/.npy, simulation_harmonics.csv, "
          f"simulation_system.yaml")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


def cmd_harmonics(args):
    system = _load_system(args.system)
    table = system.harmonics(min_amplitude=args.min_amplitude, max_q=args.max_q)
    if args.max_order:
        table = table.filter(max_order=args.max_order)
    print(table.to_text(args.n))
    if args.csv:
        table.to_csv(args.csv)
        print(f"wrote {args.csv}")


def _image_options(p):
    p.add_argument("image", help="measured image: Nanonis .sxm, Createc .dat, .npy/.npz, text matrix (.txt, .asc, "
                                 ".csv) or PNG/JPG")
    p.add_argument("--size", type=float, help="width of the image in Angstrom (needed for .npy, text matrices "
                                              "and rendered images without --scale-bar; overrides raw files)")
    p.add_argument("--channel", default="0", help="channel of a raw file: index, or a Nanonis name such as 'Z' "
                                                  "or 'Z backward'")
    p.add_argument("--scale-bar", type=float, help="length in Angstrom of a scale bar burned into a rendered image")
    p.add_argument("--colormap", default="luminance", help="colormap of a rendered image ('luminance': any map "
                                                           "monotonic in brightness; or a matplotlib name)")
    p.add_argument("--origin", default="upper", choices=["upper", "lower"],
                   help="first row of an image file/array at the top or at the bottom of the scan")


def _channel(value):
    return int(value) if str(value).lstrip("-").isdigit() else value


def _load_image(args):
    from . import analysis
    if not os.path.exists(args.image):
        sys.exit(f"error: no such file: {args.image}")
    try:
        return analysis.load(args.image, size=args.size, channel=_channel(args.channel), scale_bar=args.scale_bar,
                             colormap=args.colormap, origin=args.origin)
    except (ValueError, KeyError, IndexError) as err:
        sys.exit(f"error reading {args.image}: {err}")


def cmd_peaks(args):
    import matplotlib
    matplotlib.use("Agg")
    from . import analysis
    from .plotting import show_fft, show_image
    image = _load_image(args)
    print(f"image: {image}")
    peaks = analysis.find_peaks(image, snr=args.snr, kmax=args.kmax)
    print(peaks.to_text(args.n, lattice_columns=True))
    print("\nRead every peak as a first-order peak of a lattice: a hexagonal (triangular/honeycomb) lattice with "
          "lattice constant `a` and orientation `angle` (columns 'hexagonal'), a square lattice, or a stripe with "
          "period and angle as listed. The strongest peaks with sixfold symmetry are usually the atomic lattices; "
          "moire and high-order peaks are what `mylattice compare` explains.")
    out = args.out or os.path.splitext(os.path.basename(args.image))[0] + "_peaks"
    os.makedirs(out, exist_ok=True)
    peaks.to_csv(os.path.join(out, "measured_peaks.csv"))
    import matplotlib.pyplot as plt
    data = analysis.level(image.data)
    ny, nx = data.shape
    kmax = args.kmax or (1.25 * max(p["q"] for p in peaks) if len(peaks) else np.pi / image.dx)
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.9))
    show_image(axs[0], data, (0, nx * image.dx, 0, ny * image.dx))
    axs[0].set_title("measured image (levelled)", fontsize=10, loc="left")
    logp, kx, ky = analysis.fourier_power(data, image.dx)
    show_fft(axs[1], logp, kx, ky, kmax)
    for i, p in enumerate(peaks):
        for s in (1, -1):
            axs[1].scatter(s * p["kx"], s * p["ky"], s=70, facecolors="none", edgecolors="tab:red", lw=1)
        axs[1].annotate(str(i + 1), (p["kx"], p["ky"]), xytext=(4, 4), textcoords="offset points", fontsize=7,
                        color="tab:red")
    axs[1].set_title("Fourier power: peaks numbered as in the table", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "peaks.png"), dpi=150, bbox_inches="tight")
    print(f"\nresults in {out}/: peaks.png (numbered peaks), measured_peaks.csv")


def cmd_search(args):
    from . import analysis
    system = _load_system(args.system)
    image = _load_image(args)
    names = [l.name for l in system.layers]
    if args.layer not in names:
        sys.exit(f"error: {args.system} has no layer {args.layer!r}; its layers are {', '.join(names)}")
    layer = system.layer(args.layer)
    a_values = None
    if args.a_range:
        a_values = layer.a * (1 + np.linspace(-args.a_range, args.a_range, args.a_steps))
    angles = None
    if args.angles:
        lo, hi = args.angles
        angles = np.arange(lo, hi + 1e-9, args.step)
    elif args.step != 0.1:
        from .heterostructure import ANGLE_PERIOD
        angles = np.arange(0.0, ANGLE_PERIOD.get(layer.lattice_type, 60.0), args.step)
    print(f"searching the orientation{' and lattice constant' if a_values is not None else ''} of {args.layer} ...")
    best = analysis.search_layer(image, system, args.layer, angles=angles, a_values=a_values, snr=args.snr,
                                 max_order=args.max_order)
    print(f"{'#':>2} {'angle (deg)':>11} {'a (A)':>8} {'score':>6}  explained peaks")
    for i, r in enumerate(best):
        print(f"{i + 1:>2} {r['angle']:11.2f} {r['a']:8.4f} {r['score']:6.3f}  {r['explained']} of {r['total']}")
    if best:
        print(f"\nBest: set `angle: {best[0]['angle']:.2f}`" + (f" and `a: {best[0]['a']:.4f}`" if a_values is not None
                                                               else "") + f" for {args.layer} in {args.system}, then "
              f"run `mylattice compare`. Close scores mean several orientations explain the peaks equally well.")
        if a_values is not None and min(abs(best[0]["a"] - a_values[0]), abs(best[0]["a"] - a_values[-1])) < 1e-9:
            print("WARNING: the best lattice constant is at the edge of the searched range, which usually means a "
                  "spurious solution (with a free lattice constant many orientations explain the peaks). Prefer the "
                  "search of the angle alone with a known lattice constant.")


def cmd_compare(args):
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    from . import analysis
    system = _load_system(args.system)
    image = _load_image(args)
    print(f"image: {image}")
    out = args.out or os.path.splitext(os.path.basename(args.image))[0] + "_comparison"
    res = analysis.compare(image, system, out=out, kmax=args.kmax, min_amplitude=args.min_amplitude, snr=args.snr)
    a = res["assignments"]
    print(analysis.assignments_to_text(a, args.n))
    n_bad = sum(r["label"] == "unassigned" for r in a)
    print(f"\n{len(a) - n_bad} of {len(a)} measured peaks explained by the model.")
    if n_bad:
        print("Unassigned peaks: another lattice or superstructure, a higher order (model: order), or the geometry "
              "is not accurate enough (try `mylattice fit`).")
    print(f"results in {out}/: comparison.png, assignment.csv, measured_peaks.csv, simulation files")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


def cmd_fit(args):
    import matplotlib
    matplotlib.use("Agg")
    from .fitting import fit_image
    system = _load_system(args.system)
    out = args.out or os.path.splitext(os.path.basename(args.image))[0] + "_fit"
    try:
        fit_image(system, args.image, out=out, size=args.size, channel=_channel(args.channel),
                  colormap=args.colormap, origin=args.origin, scale_bar=args.scale_bar, a_range=args.a_range,
                  angle_range=args.angle_range, fix_geometry=args.fix_geometry, iterations=args.iterations,
                  pixels=args.pixels)
    except ImportError as err:
        sys.exit(str(err))


class _Formatter(argparse.RawDescriptionHelpFormatter):
    """Help texts with the default values (when there is one) and the description as written."""

    def _get_help_string(self, action):
        text = action.help or ""
        if action.option_strings and action.default not in (None, False, argparse.SUPPRESS) and "%(default)" not in text:
            text += " (default: %(default)s)"
        return text


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mylattice", description=__doc__, formatter_class=_Formatter)
    parser.add_argument("--version", action="store_true", help="print the version")
    parser.add_argument("--debug", action="store_true", help="show the full Python traceback of errors")
    sub = parser.add_subparsers(dest="command")

    def command(name, helptext, func):
        p = sub.add_parser(name, help=helptext, description=helptext, formatter_class=_Formatter)
        p.set_defaults(func=func)
        return p

    command("materials", "list the materials of the database", cmd_materials)

    p = command("init", "write a commented system file to edit", cmd_init)
    p.add_argument("path", help="system file to write, e.g. my_system.yaml")
    p.add_argument("--layer", action="append",
                   help="one layer per --layer: a material of `mylattice materials` (e.g. NiBr2), NAME=MATERIAL to "
                        "name it (e.g. HOPG=graphite), and :KIND to add a commensurate CDW (e.g. TaSe2-1T:sqrt13)")
    p.add_argument("--name", help="name of the system (default: the file name)")
    p.add_argument("--size", type=float, default=100.0, help="field of view of `simulate` (Angstrom)")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")

    p = command("simulate", "simulated image, its FFT and the table of harmonics", cmd_simulate)
    p.add_argument("system", help="system file (YAML/JSON), or the fit.json of a fit")
    p.add_argument("--size", type=float, help="width of the image in Angstrom (default: system file, else 100)")
    p.add_argument("--pixels", type=int, help="pixels per side (default: system file, else 256)")
    p.add_argument("--kmax", type=float, help="largest |k| shown in the FFT (1/Angstrom; default: around the "
                                              "first-order peaks)")
    p.add_argument("--min-amplitude", type=float, default=0.001,
                   help="smallest amplitude listed, relative to the strongest peak")
    p.add_argument("-n", type=int, default=30, help="number of harmonics printed")
    p.add_argument("--out", help="output folder (default: <system>_simulation)")
    p.add_argument("--show", action="store_true", help="also open the figure in a window")

    p = command("harmonics", "print the Fourier peaks of the model (order, origin, period)", cmd_harmonics)
    p.add_argument("system", help="system file (YAML/JSON)")
    p.add_argument("--min-amplitude", type=float, default=0.001,
                   help="smallest amplitude listed, relative to the strongest peak")
    p.add_argument("--max-q", type=float, help="largest |q| listed (1/Angstrom)")
    p.add_argument("--max-order", type=int, help="highest order listed")
    p.add_argument("-n", type=int, default=40, help="number of harmonics printed")
    p.add_argument("--csv", help="also write the full table to this CSV file")

    p = command("peaks", "list the peaks of a measured image (periods, angles, lattice constants)", cmd_peaks)
    _image_options(p)
    p.add_argument("--snr", type=float, default=12.0, help="detection threshold (peak / background); lower it for "
                                                           "weaker peaks")
    p.add_argument("--kmax", type=float, help="largest |k| searched (1/Angstrom)")
    p.add_argument("-n", type=int, default=30, help="number of peaks printed")
    p.add_argument("--out", help="output folder (default: <image>_peaks)")

    p = command("search", "find the orientation (and lattice constant) of a layer from the measured peaks, e.g. a "
                          "substrate seen only through the moire", cmd_search)
    p.add_argument("system", help="system file with the other layers set")
    _image_options(p)
    p.add_argument("--layer", required=True, help="name of the layer to search (as in the system file)")
    p.add_argument("--angles", type=float, nargs=2, metavar=("FROM", "TO"),
                   help="angle range in degrees (default: the whole rotation period of the lattice)")
    p.add_argument("--step", type=float, default=0.1, help="angle step (degrees)")
    p.add_argument("--a-range", type=float, help="also search the lattice constant within +-this fraction "
                                                 "(slower, and less reliable: see the tutorial)")
    p.add_argument("--a-steps", type=int, default=9, help="number of lattice constants tried with --a-range")
    p.add_argument("--max-order", type=int, default=3, help="highest order of the harmonics used to explain peaks")
    p.add_argument("--snr", type=float, default=12.0, help="peak detection threshold (peak / background)")

    p = command("compare", "label every measured peak with the harmonic of the model that produces it", cmd_compare)
    p.add_argument("system", help="system file (YAML/JSON)")
    _image_options(p)
    p.add_argument("--kmax", type=float, help="largest |k| shown and searched (1/Angstrom; default: around the "
                                              "first-order peaks)")
    p.add_argument("--min-amplitude", type=float, default=0.01,
                   help="smallest amplitude of the circled harmonics, relative to the strongest peak")
    p.add_argument("--snr", type=float, default=12.0, help="peak detection threshold (peak / background)")
    p.add_argument("-n", type=int, default=40, help="number of peaks printed")
    p.add_argument("--out", help="output folder (default: <image>_comparison)")
    p.add_argument("--show", action="store_true", help="also open the figure in a window")

    p = command("fit", "refine the parameters against a measured image (CPU; needs PyTorch)", cmd_fit)
    p.add_argument("system", help="system file with the starting values")
    _image_options(p)
    p.add_argument("--a-range", type=float, default=0.05, help="lattice constants free within +-this fraction")
    p.add_argument("--angle-range", type=float, default=3.0, help="angles free within +-this (degrees)")
    p.add_argument("--fix-geometry", action="store_true", help="keep lattice constants and angles fixed")
    p.add_argument("--iterations", type=int, default=600, help="iterations of the refinement")
    p.add_argument("--pixels", type=int, help="resolution of the fit grid (default: 256, or up to 512 when the "
                                              "first-order peaks need a finer grid; larger images are resampled)")
    p.add_argument("--out", help="output folder (default: <image>_fit)")

    args = parser.parse_args(argv)
    if args.version:
        from . import __version__
        print(f"mylattice {__version__}")
        return
    if not getattr(args, "func", None):
        parser.print_help()
        return
    if args.debug:
        args.func(args)
        return
    try:
        args.func(args)
    except KeyboardInterrupt:
        sys.exit("interrupted")
    except (ValueError, KeyError, TypeError, FileNotFoundError, IndexError, OSError) as err:
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        sys.exit(f"error: {message}\n(run with --debug for the full traceback)")


if __name__ == "__main__":
    main()
