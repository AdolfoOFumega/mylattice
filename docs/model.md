# The model

mylattice describes the image of a van der Waals heterostructure as nonlinear combinations of plane waves of
its primary lattices: atomic lattices, charge density waves (CDWs) and stripe orders. This page summarizes the
model of the paper (*Machine-learning inference of high-order moiré modulations in van der Waals heterostructures*).
Equation numbers refer to the paper.

## Primary lattices

Every primary lattice ℓ (a `Layer`) is defined by its lattice vectors **a**₁, **a**₂ (lattice type,
lattice constant `a`, orientation `angle`). Its reciprocal vectors are defined by
**b**ᵢ·**a**ⱼ = 2π δᵢⱼ. Its first-order wavevectors **g**₁ are the first shell of the reciprocal lattice:
six vectors for a triangular or honeycomb lattice, ±**b**₁ for a stripe.

Each Fourier peak is a plane wave whose crests form rows: its period d = 2π/|q| is the row spacing. For the
first-order peaks of a hexagonal (triangular or honeycomb) lattice the rows are √3/2 of the lattice constant apart
(a = 2d/√3: HOPG has its first FFT peaks at 2.13 Å for a = 2.46 Å); for square lattices and stripes d = a. The
same holds for the moiré of two hexagonal lattices: its period (the distance between equivalent stackings) is
2/√3 times the row spacing of its FFT peak.

Each lattice contributes a plane-wave field (Eq. 1)

    φ_ℓ(r) = (A_ℓ / 2) Σ_{g₁} Σ_{τ ∈ basis} exp[i g₁·(r − τ)]

with amplitude A_ℓ (`amplitude`). The amplitude is the weight of that periodicity in the measured signal. It
depends on:
- the bias (local density of states);
- the spectral weight of that lattice or charge order;
- the distance of the layer from the tip.

## Higher orders

The total field is Φ = Σ_ℓ φ_ℓ (Eq. 2). A product of n fields contains the wavevectors **g**₁ + … + **g**ₙ.
Products of one lattice (*self* contributions S_n = Σ_ℓ φ_ℓⁿ, Eq. 3) give its harmonics: the Bragg peaks of
the higher Brillouin zones. Products of several lattices (*cross* contributions C_n = Φⁿ − S_n, Eq. 3) give
the moiré peaks **g**^I − **g**^II and all higher-order mixed peaks.

The density up to order N (`order`) is (Eq. 5)

    φ(r) = Σ_{n=1..N} β^{n−1}/n! [S_n(r) + γ C_n(r)],

the expansion of the law (Eq. 4)

    φ(r) = γ F(Σ_ℓ φ_ℓ) + (1 − γ) Σ_ℓ F(φ_ℓ),    F(x) = (e^{βx} − 1)/β.

The two model parameters are:

- **β (`beta`), the nonlinearity.** The weight of order n is β^{n−1}/n!, so the higher orders decrease
  factorially. Larger β gives stronger harmonics and moiré peaks.
- **γ (`gamma`), the coupling.** It weighs the cross contributions against the self contributions:

  | γ | meaning |
  |---|---|
  | 1 | one common nonlinear response of the total field (of the measurement, or of the electrons to the combined potential) |
  | > 1 | cross contributions beyond such a common response (hybridization, charge transfer, structural relaxation) |
  | < 1 | partly separate channels to the tip (layers at different distances, different orbitals) |
  | 0 | independent contributions: no moiré |

**Gauge.** The images are normalized, so (A_ℓ, β) → (λA_ℓ, β/λ) leaves them unchanged. Only the products
β·A_ℓ matter. The fits fix A = 1 for a reference lattice.

**Choosing the order.** 3 is enough for most moiré patterns. Use 4–5 for weak high-order satellites, for
example the √3 ring of TaSe₂/HOPG or the stripe-like pattern of SnTe/NbSe₂. Higher orders cost more time
and add more peaks.

## Vacuum decay

In the Tersoff–Hamann picture, a Fourier component **q** of the surface density reaches the tip attenuated
by (Supplementary Eq. S4)

    D(q) = exp[−z (√(4κ² + q²) − 2κ)],    κ = 0.512 √(φ/eV) Å⁻¹,

where z (`z`) is an effective tip–sample distance and φ (`work_function`) the barrier height.
- **Where it is applied.** mylattice applies D(q) at the true wavevector of every harmonic, using an exact
  enumeration of the Fourier components of Eq. 5.
- **What it does.** Moiré peaks (small q, built from large wavevectors) survive the decay much better than
  the atomic lattices. This is why atomic peaks fade faster with z than the moiré.
- **z = 0** switches the decay off.
- **z is effective.** It also absorbs any instrumental broadening: a Gaussian blur of width σ acts like an
  extra z ≈ 2.4 σ² on the first Bragg shells.

## Conventions

- **Lengths** are in Å and **angles** in degrees. A lattice with `angle` α has its vector **a**₁ rotated by
  α counterclockwise from the x axis of the image.
- **Equivalent angles.** Triangular and honeycomb lattices are symmetric under 60° rotations, square lattices
  under 90°, rectangular lattices and stripes under 180°.
- **Wavevectors** k, q are in Å⁻¹ in radians: a period d gives |k| = 2π/d.
- **Where the first-order peaks lie.** Those of a triangular or honeycomb lattice at angle α point at
  α + 30° + n·60°, and |g₁| = 4π/(√3 a). A stripe of period a at angle α has its wavevector at α.
- **Peak labels** (`origin`, `label`): `NiBr2(n1,n2)` is n₁**b**₁ + n₂**b**₂ of that lattice. A peak is
  labelled by the lowest-order combination that produces it. Commensurate lattices, such as a CDW and its
  parent lattice, can put several combinations on the same wavevector; these are listed in `coincident`.
- **Images** are stored with y increasing upward (row 0 at the bottom). Text files are written top row first,
  as image files.

## What can be determined from an image

- **Geometry is robust.** Lattice constants, angles, twist angles and periods are determined to better than
  0.1 %. Lattice constants are in the units of the image: calibrate them with a lattice of known constant.
- **Amplitudes, β, γ and z are partly degenerate:**
  - only β·A is fixed by the image;
  - z trades off against β;
  - a lattice seen only through its cross terms (a substrate without visible Bragg peaks) is determined only
    through the product of its amplitude and γ.
- **Rendered images.** A PNG/JPG has an unknown colour scale, which acts as an extra nonlinearity. Use raw
  data (.sxm, .dat) when the amplitudes matter.
- **Hidden lattices can have twins.** A lattice that is only seen through the moiré can have a second
  orientation that produces the same moiré peaks with the visible lattice. `mylattice search` lists both.
