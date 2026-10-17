"""Nominal lattices of 2D materials and their common superstructures.

The values are nominal in-plane lattice constants (Angstrom) of bulk crystals or
monolayers from the literature, all flagged "verify". They are only used to centre
the priors of the ML inference, whose ranges are much wider (scanner calibration,
strain, interlayer coupling): use `rel` priors of 10-15 %, or explicit ranges.
"""
import numpy as np

# lattice_type follows Lattice2D; for STM the relevant lattice is the imaged top layer.
# phase: polytype of a single MX2 layer (transition-metal dichalcogenides and dihalides):
#   1H   trigonal prismatic coordination (the layers of 2H and 3R crystals)
#   1T   octahedral coordination (CdI2 type; the dihalides are octahedral as well, CdCl2 or CdI2 type)
#   1T', Td  distorted octahedral, with metal chains (rectangular cell: b ~ sqrt(3) a)
MATERIALS = {
    # substrates and semimetals
    "graphite": dict(lattice_type="honeycomb", a=2.461, note="HOPG; also graphene"),
    "graphene": dict(lattice_type="honeycomb", a=2.461),
    "hBN": dict(lattice_type="honeycomb", a=2.504),
    "Au111": dict(lattice_type="triangular", a=2.884, note="Au(111) surface (herringbone ignored)"),
    "Ag111": dict(lattice_type="triangular", a=2.889),
    "Cu111": dict(lattice_type="triangular", a=2.556),
    # transition-metal dichalcogenides, 1H (chalcogen lattice imaged)
    "MoS2-1H": dict(lattice_type="triangular", a=3.160, phase="1H", note="2H crystals; semiconductor"),
    "MoSe2-1H": dict(lattice_type="triangular", a=3.288, phase="1H", note="2H crystals; semiconductor"),
    "MoTe2-1H": dict(lattice_type="triangular", a=3.519, phase="1H", note="2H crystals; semiconductor"),
    "WS2-1H": dict(lattice_type="triangular", a=3.153, phase="1H", note="2H crystals; semiconductor"),
    "WSe2-1H": dict(lattice_type="triangular", a=3.282, phase="1H", note="2H crystals; semiconductor"),
    "NbS2-1H": dict(lattice_type="triangular", a=3.31, phase="1H", note="2H crystals; metal"),
    "NbSe2-1H": dict(lattice_type="triangular", a=3.44, phase="1H", cdw="3x3", note="2H crystals; CDW below 33 K"),
    "TaS2-1H": dict(lattice_type="triangular", a=3.31, phase="1H", cdw="3x3", note="2H crystals; CDW below 75 K"),
    "TaSe2-1H": dict(lattice_type="triangular", a=3.44, phase="1H", cdw="3x3",
                     note="2H crystals; CDW below 122 K"),
    # transition-metal dichalcogenides, 1T
    "NbSe2-1T": dict(lattice_type="triangular", a=3.50, phase="1T", cdw="sqrt13",
                     note="monolayers only (MBE); star-of-David CDW, Mott insulator; approximate a"),
    "TaS2-1T": dict(lattice_type="triangular", a=3.36, phase="1T", cdw="sqrt13",
                    note="star-of-David CDW (commensurate below 180 K), Mott insulator"),
    "TaSe2-1T": dict(lattice_type="triangular", a=3.48, phase="1T", cdw="sqrt13", note="star-of-David CDW"),
    "TiS2-1T": dict(lattice_type="triangular", a=3.407, phase="1T", note="semimetal"),
    "TiSe2-1T": dict(lattice_type="triangular", a=3.54, phase="1T", cdw="2x2", note="CDW below 200 K"),
    "TiTe2-1T": dict(lattice_type="triangular", a=3.777, phase="1T", note="semimetal"),
    "VS2-1T": dict(lattice_type="triangular", a=3.221, phase="1T"),
    "VSe2-1T": dict(lattice_type="triangular", a=3.35, phase="1T", cdw="4x4",
                    note="CDW below 110 K (bulk); monolayers show other CDWs (e.g. sqrt7 x sqrt3)"),
    "ZrS2-1T": dict(lattice_type="triangular", a=3.662, phase="1T", note="semiconductor"),
    "ZrSe2-1T": dict(lattice_type="triangular", a=3.770, phase="1T", note="semiconductor"),
    "HfS2-1T": dict(lattice_type="triangular", a=3.635, phase="1T", note="semiconductor"),
    "HfSe2-1T": dict(lattice_type="triangular", a=3.748, phase="1T", note="semiconductor"),
    "PtS2-1T": dict(lattice_type="triangular", a=3.543, phase="1T", note="semiconductor"),
    "PtSe2-1T": dict(lattice_type="triangular", a=3.73, phase="1T", note="semimetal (bulk), semiconductor (monolayer)"),
    "PtTe2-1T": dict(lattice_type="triangular", a=4.026, phase="1T", note="type-II Dirac semimetal"),
    "PdTe2-1T": dict(lattice_type="triangular", a=4.03, phase="1T", note="type-II Dirac semimetal"),
    "NiTe2-1T": dict(lattice_type="triangular", a=3.857, phase="1T", note="type-II Dirac semimetal"),
    "SnS2-1T": dict(lattice_type="triangular", a=3.649, phase="1T", note="main-group dichalcogenide (CdI2 type)"),
    "SnSe2-1T": dict(lattice_type="triangular", a=3.811, phase="1T", note="main-group dichalcogenide (CdI2 type)"),
    # transition-metal dichalcogenides, distorted 1T (rectangular cell of the metal chains)
    "MoTe2-1T'": dict(lattice_type="rectangular", a=3.469, b=6.33, phase="1T'",
                      note="beta (monoclinic) / Td phase; Weyl semimetal"),
    "WTe2-Td": dict(lattice_type="rectangular", a=3.477, b=6.249, phase="Td",
                    note="1T'-type; Weyl semimetal (bulk), quantum spin Hall insulator (monolayer)"),
    # transition-metal dihalides (octahedral, halogen lattice imaged) and trihalides
    "NiBr2": dict(lattice_type="triangular", a=3.70, phase="1T", note="multiferroic; spin spiral"),
    "NiCl2": dict(lattice_type="triangular", a=3.48, phase="1T"),
    "NiI2": dict(lattice_type="triangular", a=3.92, phase="1T", note="multiferroic; spin spiral"),
    "FeBr2": dict(lattice_type="triangular", a=3.78, phase="1T"),
    "CoBr2": dict(lattice_type="triangular", a=3.69, phase="1T"),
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

# Other names of the same entries: the compound alone (its common polytype) and the bulk polytype names
ALIASES = {}
for _key, _entry in MATERIALS.items():
    if "-" in _key and _entry.get("phase"):
        _formula, _phase = _key.split("-", 1)
        if _phase == "1H":
            ALIASES[f"{_formula}-2H"] = _key
            ALIASES[f"{_formula}-3R"] = _key
        if _phase in ("1T'", "Td"):
            ALIASES[f"{_formula}-1T'" if _phase == "Td" else f"{_formula}-Td"] = _key
for _formula, _key in {"MoS2": "MoS2-1H", "MoSe2": "MoSe2-1H", "MoTe2": "MoTe2-1H", "WS2": "WS2-1H",
                       "WSe2": "WSe2-1H", "NbS2": "NbS2-1H", "NbSe2": "NbSe2-1H", "TiS2": "TiS2-1T",
                       "TiSe2": "TiSe2-1T", "TiTe2": "TiTe2-1T", "VS2": "VS2-1T", "VSe2": "VSe2-1T",
                       "ZrS2": "ZrS2-1T", "ZrSe2": "ZrSe2-1T", "HfS2": "HfS2-1T", "HfSe2": "HfSe2-1T",
                       "PtS2": "PtS2-1T", "PtSe2": "PtSe2-1T", "PtTe2": "PtTe2-1T", "PdTe2": "PdTe2-1T",
                       "NiTe2": "NiTe2-1T", "SnS2": "SnS2-1T", "SnSe2": "SnSe2-1T", "WTe2": "WTe2-Td"}.items():
    ALIASES[_formula] = _key
del _key, _entry, _formula, _phase


def resolve(name):
    """Name of the database entry of a material or of one of its aliases (case-insensitive), or None."""
    if name is None:
        return None
    low = str(name).lower()
    for key in MATERIALS:
        if key.lower() == low:
            return key
    for alias, key in ALIASES.items():
        if alias.lower() == low:
            return key
    return None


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
    """Copy of the database entry of a material (case-insensitive name or alias, e.g. 'NbSe2' = 'NbSe2-1H',
    'TaS2-2H' = 'TaS2-1H'); 'name' is the name of the entry."""
    key = resolve(name)
    if key is None:
        phases = [k for k in MATERIALS if k.lower().startswith(str(name).lower() + "-")]
        if phases:
            raise KeyError(f"{name} exists in several polytypes: choose one of {', '.join(phases)}")
        raise KeyError(f"Unknown material {name!r}. Known: {', '.join(sorted(MATERIALS))} (and the compounds "
                       f"without polytype, e.g. NbSe2 = NbSe2-1H)")
    entry = dict(MATERIALS[key])
    entry["name"] = key
    return entry


def superstructure(parent_a, name):
    """Lattice constant and rotation (degrees) of a commensurate superstructure of a parent lattice."""
    if name not in SUPERSTRUCTURES:
        raise KeyError(f"Unknown superstructure {name!r}. Known: {', '.join(SUPERSTRUCTURES)}")
    entry = SUPERSTRUCTURES[name]
    return entry["scale"] * parent_a, entry["angle"]
