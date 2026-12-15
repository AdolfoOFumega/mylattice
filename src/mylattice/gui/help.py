"""
Help texts of the GUI, in one place: TOOLTIPS (one line per control) and SECTIONS (the 'How to use' cards).
docs/gui.md is generated from this file (tools/gen_gui_help.py).
"""
import panel as pn

TOOLTIPS = {
    # ------------------------------------------------------------------ system
    "preset": "Start from an example: the systems of the paper or common moire heterostructures. Everything can be "
              "edited afterwards.",
    "load_system": "Load a system file (.yaml/.json) written by mylattice (Save, `mylattice init`) or the fit.json of "
                   "an inference.",
    "save_system": "Download the system (layers, model parameters, scan size) as a YAML file. It can be loaded again "
                   "here, used with the `mylattice` command line or in Python (Heterostructure.from_file).",
    "add_layer": "Add a primary lattice: an atomic lattice from the database, a custom lattice, a stripe order or a "
                 "superstructure (CDW) of another layer.",
    "layer_name": "Label of the layer in plots and tables (e.g. HOPG, NiBr2, CDW). Must be unique.",
    "layer_source": "Database material: type and lattice constant from the 2D materials database. Custom lattice: "
                    "choose the type and the lattice constant(s). Stripe: a one-dimensional modulation of a given "
                    "period. Superstructure: a commensurate CDW of another layer, which follows its geometry.",
    "layer_material": "Material of the database (nominal bulk lattice constant; you can change it below, e.g. to the "
                      "value measured in your image). Dichalcogenides carry their polytype: 1H (trigonal "
                      "prismatic, the layers of 2H crystals), 1T (octahedral), 1T'/Td (distorted, rectangular); "
                      "the suggested CDW follows the polytype (e.g. 3x3 for 1H-NbSe2, sqrt13 for 1T-TaS2).",
    "layer_type": "Lattice type: triangular, honeycomb (two-atom basis), square, rectangular (a x b) or stripe.",
    "layer_a": "Lattice constant a in Angstrom (for a stripe: its period).",
    "layer_b": "Second lattice constant b of a rectangular lattice, in Angstrom.",
    "layer_angle": "Orientation in degrees: counterclockwise rotation of the lattice vectors from the x axis of the "
                   "image (for a stripe: direction of its wavevector). Equivalent modulo 60 deg for hexagonal lattices.",
    "layer_amplitude": "Amplitude A of the layer: how strongly it shows up in the STM signal (relative to the other "
                       "layers).",
    "layer_parent": "Layer of which this one is a commensurate superstructure (e.g. the CDW of NbSe2 or TaSe2).",
    "layer_kind": "Superstructure: 2x2, 3x3, 4x4, sqrt3 x sqrt3 R30, sqrt7, sqrt13 (star-of-David CDW of 1T-TaS2/"
                  "TaSe2), a unidirectional n x 1 stripe (as the 3x1 CDW of strained NbSe2), or custom scale/rotation.",
    "layer_mirror": "Opposite chirality of the chiral sqrt7 and sqrt13 superstructures (rotation -> -rotation).",
    "layer_scale": "Custom superstructure: lattice constant (or stripe period) divided by that of the parent.",
    "layer_rotation": "Custom superstructure: rotation relative to the parent, in degrees.",
    "remove_layer": "Remove this layer.",
    "duplicate_layer": "Add a copy of this layer (e.g. a second, twisted layer of the same material).",
    "scan_size": "Width of the simulated image in nanometres (the field of view of your scan).",
    "pixels": "Pixels per side of the simulated image. More pixels resolve shorter periods (Nyquist limit "
              "pi / pixel size) but take longer.",
    "order": "Highest order N of the model: products of up to N primary waves (3 for most moire patterns, 4-5 for "
             "weak high-order satellites). Higher orders are slower.",
    "work_function": "Barrier height (eV) that sets the decay constant kappa of the vacuum decay (4.5 eV: typical "
                     "work function).",
    "cmap_stm": "Colormap of the real-space images (paper: Blues_r).",
    "cmap_fft": "Colormap of the Fourier power (paper: inverted grey, gray_r: black peaks on white).",
    "kmax": "Largest wavevector shown in the FFT panels (1/Angstrom); 'auto' shows a bit more than the first-order "
            "peaks of the system. Lower it to zoom on the moire peaks. It cannot exceed the Nyquist wavevector "
            "pi / pixel of the scan: for atomic lattices use enough pixels (pixel < pi / |g1|, e.g. < 1 A for "
            "graphene).",
    "kmax_auto": "Choose the FFT range automatically: 1.3 times the first-order peaks (where the moire and its "
                 "satellites are); for a single lattice, up to its visible higher-order Bragg peaks (they lie at "
                 "sqrt(3), 2, sqrt(7), ... times the first-order wavevector). The vacuum decay z damps them: z = 0 "
                 "shows them at full strength.",
    "fft_contrast": "Grey-scale range of the FFT in percentiles of the shown region (lower: background, upper: peaks).",
    # ------------------------------------------------------------------ explore
    "beta": "Nonlinearity beta: the order-n terms are weighted by beta^(n-1)/n!. Larger beta = stronger harmonics and "
            "moire. Typical 0.5-6 (paper: NiBr2 6.0, SnTe 5.5, TaSe2 1.1).",
    "gamma": "Coupling gamma: weight of the cross (moire) terms relative to the self terms. 1 = a common nonlinear "
             "response of the total field; > 1 enhanced interference (hybridization, charge transfer); < 1 partly "
             "separate channels (e.g. a buried layer); 0 = no moire.",
    "z": "Effective tip-sample distance of the vacuum decay (Angstrom): damps short periods (atomic lattices) more "
         "than long ones (moire). 0 = no decay. Typical 1-6 A.",
    "amplitude_slider": "Amplitude A of this layer (relative to the others; the image is normalized).",
    "suggest": "Reset beta, gamma, z and the amplitudes to generic starting values (beta 1, gamma 1, z 2 A, first layer "
               "1, others 0.5).",
    "static_angle": "Orientation of this layer in degrees (see the System page). Superstructures follow their parent.",
    "link_angles": "Tick two or more layers to rotate them together: changing the angle of one of them (here or with "
                   "the slider of the Dynamic view) turns the others by the same amount, so that their relative "
                   "angles (twists) stay fixed, e.g. to rotate a twisted bilayer as a whole against its substrate.",
    "circles": "Circle the Fourier peaks of the model: first order coloured per layer, higher orders by order "
               "(g2 green, g3 yellow, ...). Click the legend to hide one group.",
    "orders_shown": "Orders of the harmonics that are circled.",
    "min_amplitude": "Circle only harmonics stronger than this fraction of the strongest peak.",
    "harmonics_table": "Fourier peaks of the model, strongest first: order, self or cross term, origin (integer "
                       "combination of the primary wavevectors), row spacing, lattice constant (first order) and "
                       "relative amplitude. A Fourier peak is a plane wave: its period d = 2 pi / |q| is the spacing "
                       "of its rows of crests. For the first-order peaks of a hexagonal lattice the rows are "
                       "sqrt(3)/2 of the lattice constant apart (a = 2 d / sqrt(3); HOPG: d = 2.13 A, a = 2.46 A); "
                       "for square and rectangular lattices and stripes a = d.",
    "dyn_layer": "Layer whose angle is varied with the slider; all other parameters stay fixed.",
    "dyn_range": "Half-width of the angle range of the slider around the current angle (degrees).",
    "dyn_angle": "Angle of the chosen layer: drag to see the moire pattern change in real time (a fast preview while "
                 "dragging, full resolution when released). The FFT range is set on page 1 (Display: automatic "
                 "FFT range or kmax).",
    "dyn_player": "Animate the angle through the range of the slider.",
    "dyn_apply": "Keep this angle in the system (System page and Static view).",
    "export_png": "Download the image and its FFT with the circled harmonics in the style of the paper (PNG).",
    "export_svg": "The same figure as an editable vector file (SVG, e.g. for Inkscape).",
    "export_npz": "Download the image, its Fourier power and the harmonics as a NumPy .npz file.",
    "export_csv": "Download the table of the Fourier peaks of the model (CSV, opens in any spreadsheet).",
    "export_py": "Download a Python script that rebuilds this system and simulates it.",
    # ------------------------------------------------------------------ inference: data
    "data_file": "Choose your scan: Createc .dat, Nanonis .sxm, Gwyddion/WSxM text export (.txt), NumPy .npy/.npz, "
                 "or a rendered image (PNG/JPG, needs the scan size).",
    "data_path": "Or type the path of the file on this computer (no size limit) and press Load.",
    "data_load": "Read the file given by its path.",
    "data_example": "Load a synthetic measurement of the current system (for trying the inference without data).",
    "data_channel": "Channel of the file (e.g. Z forward / Z backward, current, dI/dV).",
    "data_size": "Width of the scan in nanometres: read from the file when it stores it; change it to correct the "
                 "scanner calibration.",
    "data_origin": "For files without a fixed orientation: is the first row of the file the top (upper) or the "
                   "bottom (lower) of the scan?",
    "data_colormap": "Rendered images: how to convert the colours back to heights ('luminance' for colormaps that "
                     "brighten monotonically, or the name of the colormap used).",
    "data_center": "Centre (x, y) in nm of the region that is analysed (the dashed square), measured from the image "
                   "centre. Type it, or drag the square on the scan, to avoid defects or steps. The side of the square "
                   "is the scan size of page 1, or the field of view of the network once you choose one.",
    "data_overlay": "Circle the Fourier peaks predicted by the system of step 1, with its current parameters, on the "
                    "FFT of your scan: a check of the starting geometry, nothing is fitted (the scan rotation of the "
                    "instrument is not applied).",
    "data_snr": "Signal-to-noise threshold of the automatic peak detection in the FFT of the scan.",
    "data_from_peaks": "Read the lattices off the detected peaks: the lattice constant and angle of every layer whose "
                       "first-order peaks (or those of its CDW) are in the scan, and the orientation of hidden layers "
                       "from the moire. Your layers, their types and approximate lattice constants (within 8 %) are "
                       "kept as the starting point. Then refine (no network needed).",
    "data_undo": "Go back to the system before 'Set my system from these peaks'.",
    "data_peaks": "Detect the peaks of the FFT of the scan alone (x: local maxima above the background) and list each "
                  "with the nearest predicted harmonic of the system of step 1 and its offset. Row spacing "
                  "d = 2 pi / |k|; for a first-order peak the lattice constant (a = 2 d / sqrt(3) for hexagonal "
                  "lattices).",
    # ------------------------------------------------------------------ inference: network
    "net_folders": "Folders searched for trained networks (one per line): Documents/mylattice/networks (put "
                   "networks there by hand, e.g. the unpacked networks of the paper), the folder of the networks "
                   "trained or downloaded here, and the folders you add (remembered for the next sessions).",
    "net_add_folder": "Add a folder with networks (e.g. the unpacked paper networks).",
    "net_table": "Trained networks found, with whether they fit your scan (field of view, pixel size) and your system "
                 "(lattice types). Select one to use it.",
    "net_use": "Use the selected network for the inference.",
    "net_verify": "Check the file of the selected network against its recorded checksum.",
    "net_adopt": "Replace your system by the lattices of the selected network (names, types, typical values), so "
                 "that the system matches the network.",
    "net_refine_system": "No network fits? Refine your system of step 1 directly against the scan (needs starting "
                         "values within a few percent and degrees).",
    # ------------------------------------------------------------------ inference: results
    "run_network": "Network estimate of all parameters (seconds). Then refine for the most accurate values.",
    "run_refine": "Refine the network estimate against the scan, as in the paper (1-2 minutes on a laptop): the most "
                  "accurate parameters, with calibrated 68 % intervals.",
    "cancel": "Stop the running inference or refinement (the previous result is kept).",
    "res_view": "Show the reconstruction of the model or the residual (scan minus reconstruction; red above, blue "
                "below, colour limits +-30 % of the range of the scan as in the paper: a good fit looks pale).",
    "res_circles": "Circle the harmonics of the inferred model on both FFTs (click the legend to hide one order).",
    "res_peaks": "Mark the peaks detected in the measured FFT (x).",
    "res_table": "Inferred parameters with their 68 % intervals (network: from the network; refined: calibrated on "
                 "synthetic test images, or Laplace lower bounds when the network has no calibration).",
    "res_explore": "Open the inferred model in Explore (and step 1) to simulate it at other angles or parameters.",
    "res_save": "Download all results (fit.json, report.json, figure, arrays, script) as a zip file.",
    "res_json": "Download the inferred parameters (fit.json; it can be loaded as a system).",
    # ------------------------------------------------------------------ training
    "train_where": "Where to train: a computer cluster (through SSH and Slurm) or this computer (very slow without a "
                   "GPU).",
    "train_profile": "Cluster profile: host, remote folder, environment and Slurm partitions. Edit the profiles in "
                     "the box below and save them.",
    "train_profiles_yaml": "Cluster profiles in YAML (saved in your user folder). The Triton preset is for Aalto "
                           "University; adapt the host, the remote folder and the setup lines for your cluster.",
    "train_test": "Check that this computer can log in to the cluster without a password (SSH key) and see Slurm.",
    "train_bootstrap": "One-time setup on the cluster: create a Python environment there and install the same "
                       "version of mylattice (takes a few minutes).",
    "train_preset": "Training length: standard (the networks of the paper, several hours on a GPU), quick (about 4x "
                    "faster, somewhat less accurate) or pilot (minutes; only a test of the chain).",
    "train_name": "Name of the new network.",
    "train_rel_a": "Prior range of the lattice constants around the values of your system (+-percent).",
    "train_angle": "Prior range of the angles around your system (degrees); 0 = the full period (any orientation).",
    "train_calibrate": "After training, calibrate the uncertainties of the refinement on synthetic test images (a "
                       "few CPU hours on the cluster; needed for calibrated 68 % intervals).",
    "train_config_yaml": "Download the configuration of the network (YAML): train it yourself with `mylattice-ml "
                         "train` or `mylattice-ml cluster submit`, or keep it with your data.",
    "train_submit": "Write the configuration of the network and submit the training to the cluster (or start it on "
                    "this computer).",
    "train_jobs": "Your trainings: state, progress and messages. Results are downloaded into your networks folder.",
    "train_refresh": "Check the state of the jobs now (otherwise every two minutes).",
    "train_fetch": "Download the trained network of the selected job.",
    "train_cancel": "Cancel the selected job (scancel).",
}

SECTIONS = {
    "workflow": """
**mylattice** simulates the STM images of van der Waals heterostructures with high-order moire modulations and
infers the parameters of the model from measured scans.

1. **System**: define the primary lattices (atomic lattices, stripes, CDWs) and the scan.
2. **Explore**: set the model parameters by hand and see the image and its FFT; vary one angle in real time.
3. **Inference**: load a scan and let a trained network (plus a refinement) find all parameters.

Every control has a short explanation (the (i) icons). The paper: *Machine-learning inference of high-order moire
modulations in van der Waals heterostructures*.
""",
    "system": """
**Define your heterostructure.** Each *layer* is a primary periodicity of the scan: an atomic lattice, a stripe
order or a charge density wave. Choose a material from the database or give the lattice yourself; a CDW can be a
*superstructure* that follows its parent lattice. The model parameters (order, beta, gamma, z) are set in Explore.

Angles are counterclockwise from the x axis of the image; the twist between two layers is the difference of their
angles. A new session starts with a single triangular lattice: edit it, add layers, or load an example to see how a
system is built (a system needs at least one layer).
""",
    "explore": """
**Explore the model by hand.** The density is the sum of all products of up to N primary waves, weighted by
beta^(n-1)/n! and, for products of different layers (the moire terms), by gamma; z damps every Fourier component
by the vacuum decay of its wavevector.

*Static*: set the angles of the layers and look at the image, its FFT and the table of harmonics.
*Dynamic*: drag the angle of one layer and watch the moire pattern change.

Starting point: beta 1, gamma 1, z 2 A. The fits of the paper: NiBr2/HOPG beta 6.0, gamma 1.1, z 4.1 A;
SnTe/NbSe2 beta 5.5, gamma 0.41, z 1.9 A; TaSe2/HOPG beta 1.1, gamma ~11, z 6.5 A.
""",
    "data": """
**Load your scan.** Raw files (Createc .dat, Nanonis .sxm) keep their scan size and channels; for rendered images
give the width. The image is levelled (plane and scan lines) as for the network.

The circles are the harmonics *predicted* by your system of step 1 with its current parameters; the crosses are
the peaks *detected* in the FFT of the scan, each listed with the nearest predicted harmonic. Use it to check your
starting system: the first-order circles should sit near the strongest peaks. *Set my system from these peaks*
reads the lattice constants and angles off the detected peaks (hidden lattices from the moiré); then refine without
a network, or run a network: they determine the final parameters (Results). The examples load the systems fitted
in the paper, and their synthetic scans are simulated from those same systems, so there the circles and the peaks
coincide by construction.
""",
    "network": """
**Choose a trained network.** A network is trained once for a system (lattice types and order) and a field of view;
it can then analyse any scan of that kind within seconds. The table tells whether each network fits your scan and
system. No network fits? Train one (Train tab) or refine your system directly.

The networks of the paper are distributed separately from the code (Zenodo, with the paper): add the folder where
you unpacked them (the one with manifest.json). Networks with few training steps ("test only") come from a pilot
training: they check the training chain and are not accurate.
""",
    "results": """
**Inference.** *Run network* gives all parameters within seconds; *Refine* fits the model to the scan with the
network estimate as starting point and prior (the protocol of the paper, 1-2 minutes): use it for final values.
The reconstruction should reproduce the scan and the circled peaks of its FFT.
""",
    "training": """
**Train a network for your system and field of view.** Training takes hours on a GPU, so it runs on a computer
cluster: this page writes the configuration, submits the jobs through SSH and Slurm, follows them and downloads the
network into your networks folder. You need an SSH key for the cluster (no password prompt) and, once, the setup of
the environment there. Try the *pilot* first (minutes): it checks the whole chain.
""",
}


def tip(widget, key):
    """Attach the tooltip of `key` to a widget: its `description` if it has one, otherwise an (i) icon next to it."""
    text = TOOLTIPS[key]
    if "description" in widget.param:
        widget.description = text
        widget._mylattice_help = key
        return widget
    widget._mylattice_help = key
    return pn.Row(widget, pn.widgets.TooltipIcon(value=text, margin=(18, 0, 0, 0)), sizing_mode="stretch_width")


def info(key, title="How to use", collapsed=True):
    """Collapsible card with the help of a section."""
    return pn.Card(pn.pane.Markdown(SECTIONS[key].strip(), sizing_mode="stretch_width"), title=title,
                   collapsed=collapsed, sizing_mode="stretch_width", header_background="#eef3fa")
