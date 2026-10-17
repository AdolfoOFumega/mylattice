# The system file

A system file (YAML or JSON) describes a heterostructure: its primary lattices and the model parameters. It is
read by `mylattice simulate`, `harmonics`, `search`, `compare` and `fit`, and in Python by
`Heterostructure.from_file`. `mylattice init my_system.yaml --layer HOPG=graphite --layer NiBr2` writes a
commented template, with one layer per `--layer`:
- `NAME=MATERIAL` names a layer;
- `MATERIAL` alone uses the material name;
- `:KIND` adds a commensurate CDW, e.g. `TaSe2-1T:sqrt13`.

The results of the fits (`fitted_system.yaml`, or `fit.json` of the neural networks) can be used as system
files as well.

## Example

```yaml
name: NiBr2 on HOPG              # optional, used in titles

layers:
  - name: HOPG                   # label in tables and plots (must be unique)
    material: graphite           # from the database: lattice type and nominal lattice constant
    a: 2.42                      # optional: overrides the database value (your calibration)
    angle: 11.2                  # degrees, orientation of the lattice in the image
    amplitude: 0.43              # weight of this lattice in the image

  - name: NiBr2
    type: triangular             # without material: give type and a
    a: 3.36
    angle: 6.6
    amplitude: 1.0

  - name: stripe
    type: stripe                 # one-dimensional modulation (stripe order, unidirectional CDW)
    a: 26.6                      # period
    angle: 64.5                  # direction of its wavevector
    amplitude: 0.06

model:
  order: 3                       # truncation order N (default 3)
  beta: 5.5                      # nonlinearity (default 1)
  gamma: 1.0                     # coupling of the cross terms (default 1)
  z: 4.2                         # effective tip-sample distance, Angstrom; 0 = no vacuum decay (default 0)
  work_function: 4.5             # eV, sets the decay constant (default 4.5)

image:                           # optional: field of view of `mylattice simulate`
  size: 127.5                    # Angstrom (default 100)
  pixels: 256                    # (default 256)

# optional, written by the fits: registry and scan drift of the fitted image
shifts: [[0.01, 0.19], [0.81, 0.74], [0.22, 0.0]]   # translation of every layer, fractional coordinates
drift: [0.0197, 0.0097]                              # r_sample = M r_image, M = [[1+e1, e2], [e2, 1-e1]]
```

**Shifts and drift.**
- `shifts` (the registry) only change the real-space image.
- `drift` distorts the image like the scan distortion of the fitted measurement, and moves the Fourier peaks
  with it. The harmonics listed by `simulate`/`harmonics` are then at their apparent positions. The summary still
  gives the undistorted lattice constants and angles.
- Remove both lines to get the undistorted model, for example to compare it with another image.

**Strict keys.** Unknown keys (typos such as `angel:` or `modle:`) are reported as errors. Numbers need a
decimal point (3.36, not 3,36).

## Layers

| key | meaning |
|---|---|
| `name` | unique label (required, or a `material`) |
| `material` | name in the database (`mylattice materials`): sets `type` and `a` (and `b`). Dichalcogenides carry their polytype (`NbSe2-1H`, `TaS2-1T`, `WTe2-Td`); the bulk names (`TaS2-2H` = `TaS2-1H`) and, where one polytype is the common one, the compound alone (`NbSe2` = `NbSe2-1H`, `TiSe2` = `TiSe2-1T`) are accepted |
| `type` | `triangular`, `honeycomb`, `square`, `rectangular` or `stripe` |
| `a` | lattice constant in Å (stripe: period) |
| `b` | second lattice constant of a `rectangular` lattice |
| `angle` | orientation in degrees (default 0) |
| `amplitude` | weight A_ℓ (default 1) |

**Commensurate superstructures.** These are CDWs of one of the layers, whose geometry follows the parent
layer:

```yaml
  - name: TaSe2
    material: TaSe2-1T
    angle: 28.9
    amplitude: 0.2
  - name: CDW
    superstructure_of: TaSe2     # name of the parent layer
    kind: sqrt13                 # 2x2, 3x3, 4x4, sqrt3, sqrt7, sqrt13
    mirror: false                # opposite chirality (sqrt7, sqrt13)
    amplitude: 1.0
```

Instead of `kind`, give `scale` (a / a_parent) and `rotation` (angle − angle_parent, degrees). A
**unidirectional** CDW (e.g. 3×1) is a `stripe` whose period is three rows of the parent lattice, along one
reciprocal direction of the parent.

## Model

| key | meaning | default |
|---|---|---|
| `order` | highest order of the products of the lattice waves | 3 |
| `beta` | nonlinearity: weight of order n is β^(n−1)/n! | 1.0 |
| `gamma` | coupling: weight of the cross (moiré) contributions | 1.0 |
| `z` | effective tip–sample distance of the vacuum decay (Å) | 0.0 |
| `work_function` | barrier height (eV) | 4.5 |

See [model.md](model.md) for their meaning.
