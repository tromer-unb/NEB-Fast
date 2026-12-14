import os
import json
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from ase.io import write
from ase.constraints import FixAtoms
from ase.optimize import FIRE
from ase.mep import NEB


# ============================================================
# NEB / CI-NEB DIRETO COM MÚLTIPLOS MLIPs
# ============================================================
# Potenciais suportados:
#   "CHGNET"
#   "MACE_MP"
#   "MACE_MP_D3"
#   "MACE_MH1"
#   "MACE_MH1_D3"
#   "MACE_OFF"
#   "MACE_CUSTOM"
#   "MACE_CUSTOM_D3"
#
# Cada potencial executa um NEB/CI-NEB independente, sempre partindo
# dos mesmos endpoints e da mesma configuração geométrica.
# ============================================================


# ============================================================
# ENTRADAS - copiadas da configuração atual fornecida
# ============================================================

INITIAL_CIF = "initial.cif"
FINAL_CIF = "final.cif"

# Índices zero-based. Os VALORES (0.4 etc.) eram amplitudes aleatórias
# do método estocástico e NÃO entram no NEB determinístico.
IND_INI = {
    0: 0.4,
}

IND_FIN = {
    0: 0.4,
}

# Número TOTAL de imagens, incluindo initial e final.
# N_LAMBDA=7 no código fornecido -> aqui usamos 7 imagens NEB.
N_IMAGES = 7


# ============================================================
# QUAIS POTENCIAIS RODAR?
# ============================================================
# Para rodar apenas um:
# POTENTIALS_TO_RUN = ["MACE_MP_D3"]
#
# Para comparar vários, habilite a lista abaixo.
# Atenção: cada item executa um NEB completo.

POTENTIALS_TO_RUN = [
    "CHGNET",
     "MACE_MP",
     "MACE_MP_D3",
    # "MACE_MH1",
    # "MACE_MH1_D3",
    # "MACE_OFF",
    # "MACE_CUSTOM",
    # "MACE_CUSTOM_D3",
]

BASE_OUTPUT_DIR = "direct_cineb_multicalc"


# ============================================================
# DISPOSITIVO / PRECISÃO
# ============================================================

# CHGNet: None usa o comportamento padrão da instalação.
CHGNET_DEVICE = None  # None, "cpu", "cuda", "mps"

# MACE: "" escolhe CUDA se disponível, senão CPU.
# Pode usar "cuda", "cuda:0", "cpu", "mps" conforme a instalação.
MACE_DEVICE = ""

# Para otimização geométrica/NEB, float64 é mais conservador.
MACE_DEFAULT_DTYPE = "float64"


# ============================================================
# MACE-MP / MACE-MPA / MACE-OMAT / MATPES
# ============================================================
# O loader mace_mp aceita nomes de foundation models.
# Exemplos atuais:
#   "medium-mpa-0"          -> MACE-MPA-0
#   "medium-0b3"            -> MACE-MP-0b3
#   "medium-omat-0"         -> MACE-OMAT-0
#   "mace-matpes-pbe-0"
#   "mace-matpes-r2scan-0"
#
# "medium-mpa-0" é uma escolha geral forte para materiais.

MACE_MP_MODEL = "medium-mpa-0"


# ============================================================
# MACE-MH-1 (multi-head)
# ============================================================
# Heads úteis do mh-1 atual:
#   "omat_pbe"        -> geral, materiais/superfícies, PBE/PBE+U
#   "oc20_usemppbe"   -> superfícies/catálise, PBE
#   "matpes_r2scan"   -> materiais, r2SCAN
#   "omol"            -> molecular/organometálico, wB97M-VV10
#   "spice_wB97M"     -> molecular, wB97M-D3(BJ)
#
# Para adsorbato + superfície, eu começaria comparando:
#   omat_pbe
#   oc20_usemppbe

MACE_MH1_MODEL = "mh-1"
MACE_MH1_HEAD = "omat_pbe"


# ============================================================
# MACE-OFF
# ============================================================
# MACE-OFF é voltado a química orgânica e tem cobertura elementar limitada.
# Não use em slab inorgânico contendo elementos fora da cobertura do modelo.

MACE_OFF_MODEL = "medium"


# ============================================================
# MODELO MACE CUSTOMIZADO / FINE-TUNED
# ============================================================

MACE_CUSTOM_MODEL_PATH = "my_mace_model.model"
MACE_CUSTOM_HEAD = None  # ex.: "omat_pbe" se for multi-head


# ============================================================
# CORREÇÃO DE DISPERSÃO D3 PARA MACE
# ============================================================
# mace_mp(..., dispersion=True) usa TorchDFTD3Calculator e soma MACE + D3.
# Requer pacote adicional: torch-dftd.
#
# D3(BJ) + PBE é um default comum para MACE treinado em referências PBE.

MACE_D3_DAMPING = "bj"      # "zero", "bj", "zerom", "bjm"
MACE_D3_XC = "pbe"

# Evita dupla contagem acidental em heads que já incluem dispersão na referência.
# "omol" usa wB97M-VV10; "spice_wB97M" usa wB97M-D3(BJ).
ALLOW_POSSIBLE_DOUBLE_COUNTING_DISPERSION = False


# ============================================================
# CONFIGURAÇÃO NEB / CI-NEB
# ============================================================

NEB_METHOD = "improvedtangent"
SPRING_K = 0.10  # eV/Angstrom

USE_IDPP = True
USE_MINIMUM_IMAGE_INTERPOLATION = True

# Etapa 1: forma a banda sem climbing image.
RUN_PRE_NEB = True
PRE_NEB_FMAX = 0.10   # eV/Angstrom
PRE_NEB_STEPS = 300

# Etapa 2: CI-NEB.
RUN_CI_NEB = True
CI_NEB_FMAX = 0.05    # eV/Angstrom
CI_NEB_STEPS = 700

FIRE_DT = 0.10
FIRE_MAXSTEP = 0.20


# ============================================================
# ÁTOMOS QUE PODEM RELAXAR DURANTE O NEB
# ============================================================
# "mobile_only"
#     somente IND_INI pode relaxar.
#
# "mobile_and_neighbors"
#     IND_INI + vizinhos até RADIUS_NEIGHBOR_RELAX podem relaxar.
#     O conjunto de vizinhos é a união encontrada ao longo da banda inicial.

NEB_RELAX_MODE = "mobile_and_neighbors"
RADIUS_NEIGHBOR_RELAX = 3.5  # Angstrom


# ============================================================
# CONSTRUÇÃO DOS ENDPOINTS
# ============================================================
# False reproduz a filosofia do código anterior com substrato fixo:
# usa initial como base e substitui apenas IND_INI pelas posições-alvo IND_FIN.
# True usa final.cif inteiro, exigindo mesma ordem atômica.

USE_FULL_FINAL_STRUCTURE = False
MAP_FINAL_TARGET_USING_MIC = True

CELL_RTOL = 1.0e-5
CELL_ATOL = 1.0e-6


# ============================================================
# FILTRO GEOMÉTRICO
# ============================================================

CHECK_MIN_DISTANCES = True
ABORT_ON_BAD_INITIAL_BAND = True

MIN_DISTANCE_ALLOWED = 1.4
MIN_DISTANCE_ALLOWED_IMAGES = 1.4

ELEMENT_PAIR_DISTANCE_CONSTRAINTS = {
    # ("C", "O"): 1.00,
    # ("O", "O"): 1.40,
}


# ============================================================
# SAÍDAS
# ============================================================

SAVE_FINAL_CIFS = True
SAVE_INITIAL_BAND = True
SAVE_FINAL_BAND = True
SAVE_COMPARISON_PLOT = True


# ============================================================
# FUNÇÕES: GEOMETRIA / ENDPOINTS
# ============================================================

def normalize_pair(a, b):
    return tuple(sorted((str(a), str(b))))


def indices_from_mapping(mapping):
    if isinstance(mapping, dict):
        return [int(i) for i in mapping.keys()]
    return [int(i) for i in mapping]


def validate_mapping(initial, final, ind_ini, ind_fin):
    if len(ind_ini) != len(ind_fin):
        raise ValueError("IND_INI e IND_FIN precisam ter o mesmo tamanho.")

    if len(ind_ini) == 0:
        raise ValueError("IND_INI/IND_FIN não podem estar vazios.")

    for i, j in zip(ind_ini, ind_fin):
        if not (0 <= i < len(initial)):
            raise IndexError(f"IND_INI contém índice inválido: {i}")
        if not (0 <= j < len(final)):
            raise IndexError(f"IND_FIN contém índice inválido: {j}")

        sp_i = str(initial[i].specie)
        sp_j = str(final[j].specie)
        if sp_i != sp_j:
            raise ValueError(
                f"Mapeamento incompatível: initial[{i}]={sp_i}, "
                f"final[{j}]={sp_j}."
            )

    if not np.allclose(
        initial.lattice.matrix,
        final.lattice.matrix,
        rtol=CELL_RTOL,
        atol=CELL_ATOL,
    ):
        raise ValueError(
            "As células de initial.cif e final.cif são diferentes. "
            "Este script assume célula fixa durante o NEB."
        )

    if USE_FULL_FINAL_STRUCTURE:
        if len(initial) != len(final):
            raise ValueError(
                "USE_FULL_FINAL_STRUCTURE=True exige mesmo número de átomos."
            )
        for i in range(len(initial)):
            if str(initial[i].specie) != str(final[i].specie):
                raise ValueError(
                    "USE_FULL_FINAL_STRUCTURE=True exige mesma ordem atômica. "
                    f"Índice {i}: {initial[i].specie} != {final[i].specie}"
                )


def build_neb_endpoints(initial, final, ind_ini, ind_fin):
    start = initial.copy()

    if USE_FULL_FINAL_STRUCTURE:
        return start, final.copy()

    coords = initial.cart_coords.copy()

    for i_ini, i_fin in zip(ind_ini, ind_fin):
        if MAP_FINAL_TARGET_USING_MIC:
            f0 = np.asarray(initial.frac_coords[i_ini], dtype=float)
            f1 = np.asarray(final.frac_coords[i_fin], dtype=float)
            df = f1 - f0
            df -= np.round(df)
            target_frac = f0 + df
            target_cart = np.dot(target_frac, initial.lattice.matrix)
        else:
            target_cart = np.asarray(final.cart_coords[i_fin], dtype=float)

        coords[i_ini] = target_cart

    end = Structure(
        lattice=initial.lattice,
        species=initial.species,
        coords=coords,
        coords_are_cartesian=True,
        site_properties=initial.site_properties,
    )
    return start, end


def get_min_allowed_distance(structure, i, j, mobile_set):
    i_mobile = i in mobile_set
    j_mobile = j in mobile_set

    if not (i_mobile or j_mobile):
        return None

    if i_mobile and j_mobile:
        return float(MIN_DISTANCE_ALLOWED_IMAGES)

    pair = normalize_pair(structure[i].specie, structure[j].specie)
    return float(
        ELEMENT_PAIR_DISTANCE_CONSTRAINTS.get(pair, MIN_DISTANCE_ALLOWED)
    )


def find_bad_distance(structure, mobile_indices):
    mobile_set = set(int(i) for i in mobile_indices)

    for i in range(len(structure)):
        for j in range(i + 1, len(structure)):
            threshold = get_min_allowed_distance(
                structure, i, j, mobile_set
            )
            if threshold is None:
                continue
            d = float(structure.get_distance(i, j))
            if d < threshold:
                return i, j, d, threshold

    return None


def make_initial_band(start_structure, end_structure, n_images, mobile_indices):
    if int(n_images) < 3:
        raise ValueError("N_IMAGES precisa ser >= 3.")

    start_atoms = AseAtomsAdaptor.get_atoms(start_structure)
    end_atoms = AseAtomsAdaptor.get_atoms(end_structure)

    images = [start_atoms]
    images += [start_atoms.copy() for _ in range(int(n_images) - 2)]
    images += [end_atoms]

    # Durante IDPP, o substrato fica fixo para que o chute inicial altere
    # apenas a coordenada reativa. O conjunto relaxável definitivo é
    # configurado depois.
    mobile_set = set(int(i) for i in mobile_indices)
    temporary_fixed = [
        i for i in range(len(start_atoms)) if i not in mobile_set
    ]

    for atoms in images:
        atoms.set_constraint(FixAtoms(indices=temporary_fixed))

    neb_guess = NEB(
        images,
        k=float(SPRING_K),
        climb=False,
        method=NEB_METHOD,
    )

    neb_guess.interpolate(
        method="idpp" if USE_IDPP else "linear",
        mic=bool(USE_MINIMUM_IMAGE_INTERPOLATION),
    )

    return images


def clone_band(images):
    """Copia posições/célula/restrições, mas remove calculadoras."""
    cloned = []
    for atoms in images:
        a = atoms.copy()
        a.calc = None
        cloned.append(a)
    return cloned


def check_band_geometry(images, mobile_indices, label):
    if not CHECK_MIN_DISTANCES:
        return

    bad = []
    for i, atoms in enumerate(images):
        s = AseAtomsAdaptor.get_structure(atoms)
        issue = find_bad_distance(s, mobile_indices)
        if issue is not None:
            ia, ja, d, dmin = issue
            bad.append((i, ia, ja, d, dmin))

    if bad:
        print(f"\nAVISO: {label} contém {len(bad)} imagens com distância curta.")
        for i, ia, ja, d, dmin in bad[:20]:
            print(
                f"  imagem={i:03d}, par=({ia},{ja}), d={d:.4f} A, "
                f"mínimo={dmin:.4f} A"
            )

        if ABORT_ON_BAD_INITIAL_BAND and label.lower().startswith("banda inicial"):
            raise RuntimeError(
                "Banda inicial possui colisões geométricas. Tente IDPP, mais "
                "imagens, ou revise os endpoints/mapeamento."
            )


def neighbor_union_from_band(images, mobile_indices, radius):
    mobile = set(int(i) for i in mobile_indices)
    neighbors = set()

    for atoms in images:
        s = AseAtomsAdaptor.get_structure(atoms)
        for j in range(len(s)):
            if j in mobile:
                continue
            for i in mobile:
                if float(s.get_distance(i, j)) <= float(radius):
                    neighbors.add(j)
                    break

    return sorted(neighbors)


def prepare_constraints(images, mobile_indices):
    n_atoms = len(images[0])
    mobile = set(int(i) for i in mobile_indices)
    mode = str(NEB_RELAX_MODE).lower()

    if mode == "mobile_only":
        optimizable = set(mobile)
        neighbors = []

    elif mode == "mobile_and_neighbors":
        neighbors = neighbor_union_from_band(
            images, mobile_indices, RADIUS_NEIGHBOR_RELAX
        )
        optimizable = mobile | set(neighbors)

    else:
        raise ValueError(
            "NEB_RELAX_MODE deve ser 'mobile_only' ou 'mobile_and_neighbors'."
        )

    fixed = sorted(i for i in range(n_atoms) if i not in optimizable)

    for atoms in images:
        atoms.set_constraint(FixAtoms(indices=fixed))

    return sorted(optimizable), fixed, neighbors


# ============================================================
# FUNÇÕES: CALCULADORES
# ============================================================

def normalized_potential_name(name):
    return str(name).strip().upper()


def potential_slug(name):
    return normalized_potential_name(name).lower()


def effective_mace_device():
    return MACE_DEVICE


def check_dispersion_head_safety(head):
    head = None if head is None else str(head)
    dispersion_in_reference = {"omol", "spice_wB97M"}

    if (
        head in dispersion_in_reference
        and not ALLOW_POSSIBLE_DOUBLE_COUNTING_DISPERSION
    ):
        raise ValueError(
            f"D3 externo foi solicitado para MACE-MH-1 head='{head}', mas "
            "esse head já foi treinado contra uma referência com dispersão. "
            "Isso pode causar dupla contagem. Use MACE_MH1 sem _D3 ou mude "
            "ALLOW_POSSIBLE_DOUBLE_COUNTING_DISPERSION=True conscientemente."
        )


def build_calculator(potential):
    """
    Retorna (calculator, metadata).

    A mesma instância ASE Calculator é compartilhada entre as imagens NEB.
    O NEB é criado com allow_shared_calculator=True, em série.
    Isso evita carregar um modelo MACE grande N_IMAGES vezes na GPU.
    """
    p = normalized_potential_name(potential)

    if p == "CHGNET":
        from chgnet.model.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator

        model = CHGNet.load()
        if CHGNET_DEVICE is not None:
            model.to(CHGNET_DEVICE)

        try:
            calc = CHGNetCalculator(model=model, use_device=CHGNET_DEVICE)
        except TypeError:
            # Compatibilidade com versões em que use_device não existe.
            calc = CHGNetCalculator(model=model)

        meta = {
            "potential": p,
            "family": "CHGNet",
            "device": CHGNET_DEVICE,
            "dispersion": False,
        }
        return calc, meta

    if p in {"MACE_MP", "MACE_MP_D3", "MACE_MH1", "MACE_MH1_D3"}:
        from mace.calculators import mace_mp

        is_mh = p.startswith("MACE_MH1")
        use_d3 = p.endswith("_D3")

        if is_mh:
            model_name = MACE_MH1_MODEL
            head = MACE_MH1_HEAD
            if use_d3:
                check_dispersion_head_safety(head)

            kwargs = dict(
                model=model_name,
                device=effective_mace_device(),
                default_dtype=MACE_DEFAULT_DTYPE,
                dispersion=use_d3,
                head=head,
            )
        else:
            model_name = MACE_MP_MODEL
            head = None
            kwargs = dict(
                model=model_name,
                device=effective_mace_device(),
                default_dtype=MACE_DEFAULT_DTYPE,
                dispersion=use_d3,
            )

        if use_d3:
            kwargs.update(
                dispersion_damping=MACE_D3_DAMPING,
                dispersion_xc=MACE_D3_XC,
            )

        calc = mace_mp(**kwargs)

        meta = {
            "potential": p,
            "family": "MACE",
            "model": model_name,
            "head": head,
            "device": effective_mace_device(),
            "dtype": MACE_DEFAULT_DTYPE,
            "dispersion": use_d3,
            "dispersion_damping": MACE_D3_DAMPING if use_d3 else None,
            "dispersion_xc": MACE_D3_XC if use_d3 else None,
        }
        return calc, meta

    if p == "MACE_OFF":
        from mace.calculators import mace_off

        calc = mace_off(
            model=MACE_OFF_MODEL,
            device=effective_mace_device(),
            default_dtype=MACE_DEFAULT_DTYPE,
        )

        meta = {
            "potential": p,
            "family": "MACE-OFF",
            "model": MACE_OFF_MODEL,
            "device": effective_mace_device(),
            "dtype": MACE_DEFAULT_DTYPE,
            "dispersion": "included_in_training_reference",
        }
        return calc, meta

    if p in {"MACE_CUSTOM", "MACE_CUSTOM_D3"}:
        from mace.calculators import MACECalculator

        use_d3 = p.endswith("_D3")
        kwargs = dict(
            model_paths=MACE_CUSTOM_MODEL_PATH,
            device=effective_mace_device() or "cpu",
            default_dtype=MACE_DEFAULT_DTYPE,
        )
        if MACE_CUSTOM_HEAD is not None:
            kwargs["head"] = MACE_CUSTOM_HEAD

        base_calc = MACECalculator(**kwargs)

        if use_d3:
            check_dispersion_head_safety(MACE_CUSTOM_HEAD)
            try:
                import torch
                from ase import units
                from ase.calculators.mixing import SumCalculator
                from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
            except ImportError as exc:
                raise RuntimeError(
                    "MACE_CUSTOM_D3 requer torch-dftd. Instale o pacote e tente novamente."
                ) from exc

            dtype = torch.float64 if MACE_DEFAULT_DTYPE == "float64" else torch.float32
            d3_calc = TorchDFTD3Calculator(
                device=effective_mace_device() or "cpu",
                damping=MACE_D3_DAMPING,
                dtype=dtype,
                xc=MACE_D3_XC,
                cutoff=40.0 * units.Bohr,
                cnthr=40.0 * units.Bohr,
            )
            calc = SumCalculator([base_calc, d3_calc])
        else:
            calc = base_calc

        meta = {
            "potential": p,
            "family": "MACE-custom",
            "model_path": MACE_CUSTOM_MODEL_PATH,
            "head": MACE_CUSTOM_HEAD,
            "device": effective_mace_device(),
            "dtype": MACE_DEFAULT_DTYPE,
            "dispersion": use_d3,
            "dispersion_damping": MACE_D3_DAMPING if use_d3 else None,
            "dispersion_xc": MACE_D3_XC if use_d3 else None,
        }
        return calc, meta

    raise ValueError(
        f"Potencial '{potential}' não reconhecido. Opções: CHGNET, MACE_MP, "
        "MACE_MP_D3, MACE_MH1, MACE_MH1_D3, MACE_OFF, MACE_CUSTOM, "
        "MACE_CUSTOM_D3."
    )


def attach_shared_calculator(images, calculator):
    for atoms in images:
        atoms.calc = calculator


def calculator_smoke_test(images, calculator, potential):
    """Valida energia/forças antes do NEB longo."""
    p = normalized_potential_name(potential)
    print(f"\nTeste rápido do calculador {p}...")

    for label, atoms in [("initial", images[0]), ("final", images[-1])]:
        atoms.calc = calculator
        e = float(atoms.get_potential_energy())
        f = np.asarray(atoms.get_forces(), dtype=float)

        if not np.isfinite(e) or not np.all(np.isfinite(f)):
            raise RuntimeError(
                f"{p}: energia/forças não finitas no endpoint {label}."
            )

        print(
            f"  {label}: E={e:.10f} eV, "
            f"max|F|={np.max(np.linalg.norm(f, axis=1)):.6f} eV/A"
        )


# ============================================================
# FUNÇÕES: NEB / ANÁLISE
# ============================================================

def run_neb_stage(
    images,
    calculator,
    climb,
    fmax,
    steps,
    logfile,
    trajectory,
    mobile_indices,
):
    optimizable, fixed, neighbors = prepare_constraints(
        images, mobile_indices
    )
    attach_shared_calculator(images, calculator)

    print(f"  Átomos móveis: {sorted(mobile_indices)}")
    print(f"  Vizinhos adicionais relaxáveis: {neighbors}")
    print(f"  Total relaxável por imagem: {len(optimizable)}")
    print(f"  Total fixo por imagem: {len(fixed)}")

    neb = NEB(
        images,
        k=float(SPRING_K),
        climb=bool(climb),
        method=NEB_METHOD,
        allow_shared_calculator=True,
    )

    dyn = FIRE(
        neb,
        logfile=logfile,
        trajectory=trajectory,
        dt=float(FIRE_DT),
        maxstep=float(FIRE_MAXSTEP),
    )
    dyn.run(fmax=float(fmax), steps=int(steps))

    return bool(dyn.converged())


def cumulative_mobile_path_coordinate(images, mobile_indices):
    idx = np.asarray(mobile_indices, dtype=int)
    coord = [0.0]

    for a, b in zip(images[:-1], images[1:]):
        sa = AseAtomsAdaptor.get_structure(a)
        sb = AseAtomsAdaptor.get_structure(b)

        fa = sa.frac_coords[idx]
        fb = sb.frac_coords[idx]
        df = fb - fa
        df -= np.round(df)
        dc = np.dot(df, sa.lattice.matrix)

        rms = float(np.sqrt(np.mean(np.sum(dc * dc, axis=1))))
        coord.append(coord[-1] + rms)

    total = coord[-1]
    if total <= 1.0e-14:
        return np.linspace(0.0, 1.0, len(images))

    return np.asarray(coord, dtype=float) / total


def evaluate_band(images, mobile_indices, potential, metadata):
    energies = np.array(
        [float(atoms.get_potential_energy()) for atoms in images],
        dtype=float,
    )

    idx = np.asarray(mobile_indices, dtype=int)
    mobile_fmax = []
    total_fmax = []

    for atoms in images:
        f = np.asarray(atoms.get_forces(), dtype=float)
        total_fmax.append(float(np.max(np.linalg.norm(f, axis=1))))
        mobile_fmax.append(
            float(np.max(np.linalg.norm(f[idx], axis=1)))
        )

    reaction_coordinate = cumulative_mobile_path_coordinate(
        images, mobile_indices
    )
    lambda_linear = np.linspace(0.0, 1.0, len(images))
    relative = energies - energies[0]

    rows = []
    for i in range(len(images)):
        row = {
            "potential": normalized_potential_name(potential),
            "image": i,
            "lambda_linear": float(lambda_linear[i]),
            "reaction_coordinate_mobile": float(reaction_coordinate[i]),
            "energy_eV": float(energies[i]),
            "delta_E_eV": float(relative[i]),
            "max_mobile_force_eV_per_A": float(mobile_fmax[i]),
            "max_total_force_eV_per_A": float(total_fmax[i]),
        }

        # Metadados simples repetidos no CSV ajudam a rastrear o cálculo.
        for key in [
            "family", "model", "model_path", "head", "dtype",
            "dispersion", "dispersion_damping", "dispersion_xc"
        ]:
            if key in metadata:
                row[key] = metadata[key]

        rows.append(row)

    return pd.DataFrame(rows)


def save_band_xyz(images, path, energy_df=None):
    atoms_list = []

    for i, atoms in enumerate(images):
        a = atoms.copy()
        a.calc = None

        if energy_df is not None:
            row = energy_df.iloc[i]
            a.info["image"] = int(i)
            a.info["potential"] = str(row["potential"])
            a.info["energy_eV"] = float(row["energy_eV"])
            a.info["delta_E_eV"] = float(row["delta_E_eV"])
            a.info["reaction_coordinate_mobile"] = float(
                row["reaction_coordinate_mobile"]
            )

        atoms_list.append(a)

    write(path, atoms_list)


def save_final_cifs(images, directory):
    if not SAVE_FINAL_CIFS:
        return

    os.makedirs(directory, exist_ok=True)
    for i, atoms in enumerate(images):
        s = AseAtomsAdaptor.get_structure(atoms)
        s.to(filename=os.path.join(directory, f"image_{i:03d}.cif"))


def save_metadata(metadata, path, extra=None):
    payload = dict(metadata)
    if extra:
        payload.update(extra)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def plot_profile(df, path, title):
    plt.figure(figsize=(7, 5))
    plt.plot(
        df["reaction_coordinate_mobile"],
        df["delta_E_eV"],
        marker="o",
    )
    plt.xlabel("Coordenada de reação normalizada (RMSD dos átomos móveis)")
    plt.ylabel("DeltaE (eV)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def run_one_potential(
    potential,
    initial_band_template,
    mobile_indices,
):
    p = normalized_potential_name(potential)
    slug = potential_slug(p)
    outdir = os.path.join(BASE_OUTPUT_DIR, slug)
    os.makedirs(outdir, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"POTENCIAL: {p}")
    print("=" * 78)

    # Cada potencial parte EXATAMENTE da mesma banda inicial.
    images = clone_band(initial_band_template)

    calculator, metadata = build_calculator(p)

    prepare_constraints(images, mobile_indices)
    attach_shared_calculator(images, calculator)
    calculator_smoke_test(images, calculator, p)

    if SAVE_INITIAL_BAND:
        save_band_xyz(
            images,
            os.path.join(outdir, "neb_initial_band.xyz"),
        )

    pre_converged = None
    if RUN_PRE_NEB:
        print("\nETAPA 1: NEB padrão")
        pre_converged = run_neb_stage(
            images=images,
            calculator=calculator,
            climb=False,
            fmax=PRE_NEB_FMAX,
            steps=PRE_NEB_STEPS,
            logfile=os.path.join(outdir, "pre_neb.log"),
            trajectory=os.path.join(outdir, "pre_neb.traj"),
            mobile_indices=mobile_indices,
        )
        print(f"  Convergiu NEB padrão: {pre_converged}")

    ci_converged = None
    if RUN_CI_NEB:
        print("\nETAPA 2: CI-NEB")
        ci_converged = run_neb_stage(
            images=images,
            calculator=calculator,
            climb=True,
            fmax=CI_NEB_FMAX,
            steps=CI_NEB_STEPS,
            logfile=os.path.join(outdir, "ci_neb.log"),
            trajectory=os.path.join(outdir, "ci_neb.traj"),
            mobile_indices=mobile_indices,
        )
        print(f"  Convergiu CI-NEB: {ci_converged}")

    prepare_constraints(images, mobile_indices)
    attach_shared_calculator(images, calculator)
    df = evaluate_band(images, mobile_indices, p, metadata)

    df["pre_neb_converged"] = pre_converged
    df["ci_neb_converged"] = ci_converged
    df["neb_method"] = NEB_METHOD
    df["spring_k_eV_per_A"] = SPRING_K
    df["relax_mode"] = NEB_RELAX_MODE

    csv_path = os.path.join(outdir, "cineb_energy_profile.csv")
    df.to_csv(csv_path, index=False)

    if SAVE_FINAL_BAND:
        save_band_xyz(
            images,
            os.path.join(outdir, "cineb_final_band.xyz"),
            df,
        )

    save_final_cifs(
        images,
        os.path.join(outdir, "final_cifs"),
    )

    plot_profile(
        df,
        os.path.join(outdir, "cineb_energy_profile.png"),
        f"CI-NEB direto - {p}",
    )

    barrier = float(df["delta_E_eV"].max())
    imax = int(df["delta_E_eV"].idxmax())
    reaction_energy = float(df.iloc[-1]["delta_E_eV"])

    summary = {
        "potential": p,
        "barrier_eV": barrier,
        "barrier_image": imax,
        "barrier_reaction_coordinate": float(
            df.loc[imax, "reaction_coordinate_mobile"]
        ),
        "reaction_energy_eV": reaction_energy,
        "pre_neb_converged": pre_converged,
        "ci_neb_converged": ci_converged,
    }
    summary.update(metadata)

    save_metadata(
        metadata,
        os.path.join(outdir, "calculator_metadata.json"),
        extra={
            "neb_method": NEB_METHOD,
            "spring_k_eV_per_A": SPRING_K,
            "n_images": N_IMAGES,
            "pre_neb_fmax": PRE_NEB_FMAX,
            "ci_neb_fmax": CI_NEB_FMAX,
            "relax_mode": NEB_RELAX_MODE,
            "radius_neighbor_relax_A": RADIUS_NEIGHBOR_RELAX,
        },
    )

    print("\nRESULTADO")
    print(f"  Potencial: {p}")
    print(f"  Barreira: {barrier:.8f} eV")
    print(f"  Imagem TS aproximada: {imax}")
    print(f"  DeltaE reação: {reaction_energy:.8f} eV")
    print(f"  Saída: {outdir}")

    return summary, df


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

    mobile_initial = indices_from_mapping(IND_INI)
    mobile_final = indices_from_mapping(IND_FIN)

    print("Carregando endpoints...")
    initial = Structure.from_file(INITIAL_CIF)
    final = Structure.from_file(FINAL_CIF)

    validate_mapping(
        initial,
        final,
        mobile_initial,
        mobile_final,
    )

    start, end = build_neb_endpoints(
        initial,
        final,
        mobile_initial,
        mobile_final,
    )

    print(f"  initial = {INITIAL_CIF}")
    print(f"  final   = {FINAL_CIF}")
    print(f"  átomos móveis initial = {mobile_initial}")
    print(f"  alvos final = {mobile_final}")
    print(f"  N_IMAGES = {N_IMAGES}")
    print(f"  NEB_METHOD = {NEB_METHOD}")
    print(f"  SPRING_K = {SPRING_K} eV/A")
    print(f"  USE_IDPP = {USE_IDPP}")
    print(f"  NEB_RELAX_MODE = {NEB_RELAX_MODE}")
    print(f"  POTENTIALS_TO_RUN = {POTENTIALS_TO_RUN}")

    print("\nConstruindo UMA banda inicial comum para todos os potenciais...")
    initial_band_template = make_initial_band(
        start,
        end,
        N_IMAGES,
        mobile_initial,
    )

    check_band_geometry(
        initial_band_template,
        mobile_initial,
        "Banda inicial comum",
    )

    save_band_xyz(
        initial_band_template,
        os.path.join(BASE_OUTPUT_DIR, "common_initial_band.xyz"),
    )

    summaries = []
    profiles = {}

    for potential in POTENTIALS_TO_RUN:
        summary, df = run_one_potential(
            potential,
            initial_band_template,
            mobile_initial,
        )
        summaries.append(summary)
        profiles[normalized_potential_name(potential)] = df

    summary_df = pd.DataFrame(summaries)
    summary_path = os.path.join(
        BASE_OUTPUT_DIR,
        "potential_comparison_summary.csv",
    )
    summary_df.to_csv(summary_path, index=False)

    if SAVE_COMPARISON_PLOT and len(profiles) > 0:
        plt.figure(figsize=(8, 5.5))
        for potential, df in profiles.items():
            plt.plot(
                df["reaction_coordinate_mobile"],
                df["delta_E_eV"],
                marker="o",
                label=potential,
            )

        plt.xlabel("Coordenada de reação normalizada (RMSD dos átomos móveis)")
        plt.ylabel("DeltaE (eV)")
        plt.title("Comparação CI-NEB entre potenciais")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(BASE_OUTPUT_DIR, "potential_comparison.png"),
            dpi=300,
        )
        plt.close()

    print("\n" + "=" * 78)
    print("COMPARAÇÃO FINAL")
    print("=" * 78)
    if len(summary_df) > 0:
        cols = [
            c for c in [
                "potential", "model", "head", "dispersion",
                "barrier_eV", "reaction_energy_eV",
                "pre_neb_converged", "ci_neb_converged"
            ]
            if c in summary_df.columns
        ]
        print(summary_df[cols].to_string(index=False))

    print(f"\nResumo CSV: {summary_path}")


if __name__ == "__main__":
    main()
