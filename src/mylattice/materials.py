"""Nominal lattices of 2D materials and their common superstructures.

The values are nominal in-plane lattice constants (Angstrom) of bulk crystals or
monolayers from the literature, all flagged "verify". They are only used to centre
the priors of the ML inference, whose ranges are much wider (scanner calibration,
strain, interlayer coupling): use `rel` priors of 10-15 %, or explicit ranges.
"""
import numpy as np

# lattice_type follows Lattice2D; for STM the relevant lattice is the imaged top layer
MATERIALS = {
    # substrates and semimetals
    "graphite": dict(lattice_type="honeycomb", a=2.461, note="HOPG; also graphene"),
    "graphene": dict(lattice_type="honeycomb", a=2.461),
    "hBN": dict(lattice_type="honeycomb", a=2.504),
    "Au111": dict(lattice_type="triangular", a=2.884, note="Au(111) surface (herringbone ignored)"),
    "Ag111": dict(lattice_type="triangular", a=2.889),
    "Cu111": dict(lattice_type="triangular", a=2.556),
    # transition-metal dichalcogenides (chalcogen lattice imaged)
    "MoS2": dict(lattice_type="triangular", a=3.160),
    "MoSe2": dict(lattice_type="triangular", a=3.288),
    "MoTe2": dict(lattice_type="triangular", a=3.519, note="2H phase"),
    "WS2": dict(lattice_type="triangular", a=3.153),
    "WSe2": dict(lattice_type="triangular", a=3.282),
    "NbSe2": dict(lattice_type="triangular", a=3.44, cdw="3x3", note="2H; CDW below 33 K"),
    "NbS2": dict(lattice_type="triangular", a=3.31),
    "TaS2-2H": dict(lattice_type="triangular", a=3.31, cdw="3x3"),
    "TaSe2-2H": dict(lattice_type="triangular", a=3.44, cdw="3x3"),
    "TaS2-1T": dict(lattice_type="triangular", a=3.36, cdw="sqrt13"),
    "TaSe2-1T": dict(lattice_type="triangular", a=3.48, cdw="sqrt13"),
    "TiSe2": dict(lattice_type="triangular", a=3.54, cdw="2x2"),
    "VSe2": dict(lattice_type="triangular", a=3.35, cdw="4x4"),
    "PtSe2": dict(lattice_type="triangular", a=3.73),
    "PdTe2": dict(lattice_type="triangular", a=4.03),
    # transition-metal dihalides and trihalides (halogen lattice imaged for dihalides)
    "NiBr2": dict(lattice_type="triangular", a=3.70, note="multiferroic; spin spiral"),
    "NiCl2": dict(lattice_type="triangular", a=3.48),
    "NiI2": dict(lattice_type="triangular", a=3.92, note="multiferroic; spin spiral"),
    "FeBr2": dict(lattice_type="triangular", a=3.78),
    "CoBr2": dict(lattice_type="triangular", a=3.69),
    "CrCl3": dict(lattice_type="honeycomb", a=5.94, note="Cr honeycomb; STM often images the Cl lattice"),
    "CrBr3": dict(lattice_type="honeycomb", a=6.30, note="Cr honeycomb; STM often images the Br lattice"),
    "CrI3": dict(lattice_type="honeycomb", a=6.87, note="Cr honeycomb; STM often images the I lattice"),
    # topological insulators (quintuple layers)
    "Bi2Se3": dict(lattice_type="triangular", a=4.14),
    "Bi2Te3": dict(lattice_type="triangular", a=4.38),
    "Sb2Te3": dict(lattice_type="triangular", a=4.26),
    # rectangular and square lattices
    "SnTe": dict(lattice_type="rectangular", a=4.33, b=4.54,
                 note="few-layer SnTe (distorted); lattice constants depend on thickness and strain"),
    "black_phosphorus": dict(lattice_type="rectangular", a=3.31, b=4.38),
    "FeSe": dict(lattice_type="square", a=3.77),
}

# Commensurate superstructures: lattice constant scale and rotation (degrees) relative to the parent
SUPERSTRUCTURES = {
    "2x2": dict(scale=2.0, angle=0.0),
    "3x3": dict(scale=3.0, angle=0.0),
    "4x4": dict(scale=4.0, angle=0.0),
    "sqrt3": dict(scale=np.sqrt(3.0), angle=30.0),
    "sqrt7": dict(scale=np.sqrt(7.0), angle=np.degrees(np.arctan(np.sqrt(3.0) / 5.0))),
    "sqrt13": dict(scale=np.sqrt(13.0), angle=13.897886248014),
}


def get_material(name):
    """Copy of the database entry of a material (case-insensitive name)."""
    for key, value in MATERIALS.items():
        if key.lower() == str(name).lower():
            entry = dict(value)
            entry["name"] = key
            return entry
    raise KeyError(f"Unknown material {name!r}. Known: {', '.join(sorted(MATERIALS))}")


def superstructure(parent_a, name):
    """Lattice constant and rotation (degrees) of a commensurate superstructure of a parent lattice."""
    if name not in SUPERSTRUCTURES:
        raise KeyError(f"Unknown superstructure {name!r}. Known: {', '.join(SUPERSTRUCTURES)}")
    entry = SUPERSTRUCTURES[name]
    return entry["scale"] * parent_a, entry["angle"]
