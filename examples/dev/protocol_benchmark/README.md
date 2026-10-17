# Network + refinement vs. peaks + refinement (no network)

Benchmark of the two inference protocols on synthetic test images of the four networks of the paper
(`tools/compare_protocols.py`; Triton, October 2026, code of commit 42b44e8):

- **network + refinement** (the protocol of the paper): network estimate, moiré twins screened, refinement with the
  network posterior as prior (`mylattice.ml.api.infer_network` + `refine`);
- **peaks + refinement** (no network): the nominal system (the centres of the network priors, i.e. the database
  lattice constants and arbitrary angles), `analysis.start_from_peaks` (the GUI button *Set my system from these
  peaks*), then `ml.api.refine_from_system` (*No network: refine my system*).

Images: 6 per set, from the test split of each network config (**wide**: the whole training range) or of its
step-2 config (**local**: narrow priors around the parameters inferred for the measured image of the paper), with
the STM artifacts of the training images (noise, scan lines, drift, ...). *Geometry ok*: lattice constants within
0.5 % and angles within 0.2° of the truth for every lattice with at least 10 % of the amplitude of the reference.

## Summary

| system | images | network only | network + refinement | peaks + refinement |
|---|---|---|---|---|
| Fig. 1 bilayer | local / wide | 5/6, 6/6 | 6/6, 6/6 | 2/6, 3/6 |
| NiBr₂/HOPG | local / wide | 4/6, 4/6 | 5/6, 4/6 | 3/6, 0/6 |
| SnTe/NbSe₂ | local / wide | 2/6, 1/6 | 5/6, 5/6 | 1/6, 3/6 |
| TaSe₂/HOPG | local / wide | 6/6, 6/6 | 6/6, 6/6 | 6/6, 6/6 |
| **all** | | **34/48** | **43/48** | **24/48** |

Network + refinement also gives much better amplitudes, β A and γ (e.g. Fig. 1: median γ error 7–11 % against
33–91 %); peaks + refinement is faster (18–55 s against 52–147 s per image on 4 CPU cores). Peaks + refinement fails
where a lattice is seen only through the moiré or has weak first-order peaks (HOPG under NiBr₂, NbSe₂ and the CDW
under SnTe): the moiré allows several geometries (moiré twins) and a local refinement keeps the one it starts from.
It is as good as the network for TaSe₂/HOPG, whose strong CDW fixes the geometry (HOPG and TaSe₂ are tied to it).

Rerun (one bundle of images per call; see the docstring of the tool):

```bash
python tools/compare_protocols.py --networks NETWORKS --system nibr2_hopg --images local --start 0 --count 6 \
    --out nibr2_hopg_local_000.json
python tools/compare_protocols.py --summary examples/dev/protocol_benchmark/*.json
```

## Details per lattice
### fig1_bilayer, local images (6 images)
| protocol | geometry ok (main lattices) | I: median a err, angle err (ok) | II: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|
| network estimate only | 5/6 | 0.08 %, 0.01° (6/6) | 0.16 %, 0.11° (5/6) | 14 % | 20 % | 0.02 |  |  |
| network + refinement (paper) | 6/6 | 0.01 %, 0.00° (6/6) | 0.01 %, 0.00° (6/6) | 12 % | 11 % | 0.02 | 0.951 | 64 |
| start from the peaks only | 2/6 | 1.48 %, 5.88° (2/6) | 0.17 %, 0.04° (6/6) | 274 % | 371 % | 1.06 |  |  |
| peaks + refinement (no network) | 2/6 | 3.94 %, 6.63° (3/6) | 0.07 %, 0.05° (4/6) | 106 % | 91 % | 0.33 | 0.886 | 23 |

start from the peaks, per lattice: I: peaks 3, moire search 3; II: peaks 4, moire search 2

### fig1_bilayer, wide images (6 images)
| protocol | geometry ok (main lattices) | I: median a err, angle err (ok) | II: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|
| network estimate only | 6/6 | 0.07 %, 0.00° (6/6) | 0.07 %, 0.03° (6/6) | 12 % | 10 % | 0.04 |  |  |
| network + refinement (paper) | 6/6 | 0.01 %, 0.00° (6/6) | 0.01 %, 0.00° (6/6) | 6 % | 7 % | 0.02 | 0.952 | 52 |
| start from the peaks only | 2/6 | 0.26 %, 0.24° (3/6) | 0.84 %, 0.56° (2/6) | 274 % | 371 % | 1.06 |  |  |
| peaks + refinement (no network) | 3/6 | 0.03 %, 0.01° (4/6) | 3.32 %, 0.82° (3/6) | 102 % | 33 % | 0.27 | 0.895 | 18 |

start from the peaks, per lattice: I: peaks 4, moire search 2; II: peaks 3, moire search 3

### nibr2_hopg, local images (6 images)
| protocol | geometry ok (main lattices) | HOPG: median a err, angle err (ok) | NiBr2: median a err, angle err (ok) | stripe: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| network estimate only | 4/6 | 0.18 %, 0.11° (4/6) | 0.07 %, 0.04° (5/6) | 0.63 %, 0.28° (1/6) | 30 % | 30 % | 0.08 |  |  |
| network + refinement (paper) | 5/6 | 0.03 %, 0.02° (4/6) | 0.01 %, 0.01° (6/6) | 1.16 %, 0.35° (2/6) | 30 % | 45 % | 0.07 | 0.838 | 63 |
| start from the peaks only | 2/6 | 1.70 %, 5.93° (3/6) | 0.18 %, 0.09° (5/6) | 3.98 %, 32.76° (0/6) | 296 % | 538 % | 2.02 |  |  |
| peaks + refinement (no network) | 3/6 | 1.72 %, 5.01° (3/6) | 0.04 %, 0.02° (5/6) | 1.90 %, 32.60° (1/6) | 41 % | 122 % | 0.42 | 0.776 | 34 |

start from the peaks, per lattice: HOPG: peaks 3, moire search 3; NiBr2: peaks 5, moire search 1; stripe: moire search 6

### nibr2_hopg, wide images (6 images)
| protocol | geometry ok (main lattices) | HOPG: median a err, angle err (ok) | NiBr2: median a err, angle err (ok) | stripe: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| network estimate only | 4/6 | 0.23 %, 0.13° (4/6) | 0.08 %, 0.01° (6/6) | 0.98 %, 1.70° (1/6) | 43 % | 23 % | 0.15 |  |  |
| network + refinement (paper) | 4/6 | 0.03 %, 0.01° (4/6) | 0.02 %, 0.00° (6/6) | 4.32 %, 2.42° (1/6) | 29 % | 50 % | 0.12 | 0.835 | 79 |
| start from the peaks only | 0/6 | 6.95 %, 8.30° (1/6) | 6.23 %, 7.25° (2/6) | 28.76 %, 57.19° (0/6) | 296 % | 538 % | 2.02 |  |  |
| peaks + refinement (no network) | 0/6 | 7.20 %, 8.60° (0/6) | 4.69 %, 5.68° (3/6) | 26.64 %, 59.29° (0/6) | 143 % | 536 % | 0.47 | 0.680 | 35 |

start from the peaks, per lattice: HOPG: peaks 3, moire search 3; NiBr2: peaks 2, moire search 4; stripe: peaks 1, moire search 5

### snte_nbse2, local images (6 images)
| protocol | geometry ok (main lattices) | SnTe: median a err, angle err (ok) | NbSe2: median a err, angle err (ok) | CDW1Q: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| network estimate only | 2/6 | 0.24 %, 0.13° (4/6) | 0.56 %, 7.34° (1/6) | 1.09 %, 2.28° (0/6) | 20 % | 103 % | 0.11 |  |  |
| network + refinement (paper) | 5/6 | 0.19 %, 0.01° (5/6) | 0.93 %, 7.00° (3/6) | 0.30 %, 0.11° (4/6) | 11 % | 112 % | 0.07 | 0.860 | 147 |
| start from the peaks only | 0/6 | 3.75 %, 0.30° (0/6) | 0.72 %, 1.65° (2/6) | 7.67 %, 25.86° (0/6) | 380 % | 1028 % | 1.01 |  |  |
| peaks + refinement (no network) | 1/6 | 1.00 %, 0.05° (2/6) | 1.01 %, 1.36° (2/6) | 2.05 %, 24.69° (0/6) | 131 % | 295 % | 0.20 | 0.772 | 55 |

start from the peaks, per lattice: SnTe: peaks 5, moire search 1; NbSe2: peaks 3, moire search 3; CDW1Q: moire search 6

### snte_nbse2, wide images (6 images)
| protocol | geometry ok (main lattices) | SnTe: median a err, angle err (ok) | NbSe2: median a err, angle err (ok) | CDW1Q: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| network estimate only | 1/6 | 0.12 %, 0.15° (3/6) | 2.10 %, 0.84° (2/6) | 0.67 %, 1.23° (0/6) | 12 % | 79 % | 0.10 |  |  |
| network + refinement (paper) | 5/6 | 0.06 %, 0.01° (5/6) | 0.64 %, 2.53° (3/6) | 0.08 %, 0.03° (5/6) | 12 % | 75 % | 0.19 | 0.874 | 127 |
| start from the peaks only | 0/6 | 2.51 %, 0.22° (0/6) | 0.16 %, 5.54° (3/6) | 6.36 %, 9.26° (2/6) | 380 % | 1028 % | 1.01 |  |  |
| peaks + refinement (no network) | 3/6 | 0.46 %, 0.02° (3/6) | 1.15 %, 4.41° (3/6) | 11.98 %, 9.30° (2/6) | 47 % | 401 % | 0.41 | 0.855 | 37 |

start from the peaks, per lattice: SnTe: peaks 6; NbSe2: peaks 3, moire search 3; CDW1Q: peaks 3, moire search 3

### tase2_hopg, local images (6 images)
| protocol | geometry ok (main lattices) | HOPG: median a err, angle err (ok) | TaSe2: median a err, angle err (ok) | CDW: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| network estimate only | 6/6 | 0.06 %, 0.02° (6/6) | 0.06 %, 0.02° (6/6) | 0.06 %, 0.02° (6/6) | 9 % | 26 % | 0.23 |  |  |
| network + refinement (paper) | 6/6 | 0.01 %, 0.01° (6/6) | 0.01 %, 0.01° (6/6) | 0.01 %, 0.01° (6/6) | 7 % | 22 % | 0.16 | 0.827 | 69 |
| start from the peaks only | 4/6 | 0.28 %, 0.03° (4/6) | 0.28 %, 0.03° (4/6) | 0.28 %, 0.03° (4/6) | 296 % | 538 % | 2.42 |  |  |
| peaks + refinement (no network) | 6/6 | 0.03 %, 0.02° (6/6) | 0.03 %, 0.02° (6/6) | 0.03 %, 0.02° (6/6) | 15 % | 116 % | 0.46 | 0.840 | 39 |

start from the peaks, per lattice: CDW: peaks 4, moire search 2

### tase2_hopg, wide images (6 images)
| protocol | geometry ok (main lattices) | HOPG: median a err, angle err (ok) | TaSe2: median a err, angle err (ok) | CDW: median a err, angle err (ok) | beta A | gamma | z (A) | corr | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| network estimate only | 6/6 | 0.04 %, 0.03° (6/6) | 0.04 %, 0.03° (6/6) | 0.04 %, 0.03° (6/6) | 20 % | 15 % | 0.43 |  |  |
| network + refinement (paper) | 6/6 | 0.02 %, 0.01° (6/6) | 0.02 %, 0.01° (6/6) | 0.02 %, 0.01° (6/6) | 12 % | 18 % | 0.42 | 0.828 | 64 |
| start from the peaks only | 3/6 | 1.17 %, 0.11° (3/6) | 1.17 %, 0.11° (3/6) | 1.17 %, 0.11° (3/6) | 296 % | 538 % | 2.42 |  |  |
| peaks + refinement (no network) | 6/6 | 0.04 %, 0.02° (6/6) | 0.04 %, 0.02° (6/6) | 0.04 %, 0.02° (6/6) | 8 % | 82 % | 0.51 | 0.828 | 38 |

start from the peaks, per lattice: CDW: peaks 2, moire search 4

geometry ok: lattice constants within 0.5 % and angles within 0.2 deg of the truth, for every lattice with at least 10 % of the amplitude of the reference; per lattice: median absolute errors and the number of images within these limits; beta A (gauge-free), gamma: median relative errors; corr: real-space correlation of the final reconstruction with the image.
