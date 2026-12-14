import os
import shutil
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from ase.io import write
from ase.constraints import FixAtoms
from ase.optimize import FIRE
from ase.vibrations import Vibrations
from ase.thermochemistry import HarmonicThermo
from ase.data import atomic_numbers, covalent_radii

from chgnet.model.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator


# ============================================================
# Escolha do código usado para DeltaG
# ============================================================
# Opções:
#   CODE_USED = "CHGNET"
#   CODE_USED = "GPAW"
#
# CHGNet sempre será usado para gerar o envelope e escolher as melhores
# estruturas. Esta variável controla apenas o cálculo termoquímico:
# E + ZPE + G_vib.

CODE_USED = "CHGNET"
# CODE_USED = "GPAW"


# ============================================================
# Parâmetros do usuário
# ============================================================

INITIAL_CIF = "initial.cif"
FINAL_CIF = "final.cif"
##INITIAL_CIF = "relaxed_final.cif"
##FINAL_CIF = "relaxed_initial.cif"
# Para caminho reverso, use por exemplo:
# INITIAL_CIF = "relaxed_final.cif"
# FINAL_CIF = "relaxed_initial.cif"

OUTPUT_DIR = "stochastic_cluster_path_chgnet"
ALL_RESULTS_CSV = "all_stochastic_trials.csv"
BEST_RESULTS_CSV = "final_clustered_path.csv"
PLOT_FILE = "energy_barrier_clustered_path_deltaE_deltaG.png"

BEST_CONCATENATED_XYZ = "final_path_concatenated.xyz"

# Índices dos átomos móveis no initial.cif
# Índices zero-based.
#
# Agora cada átomo tem seu próprio deslocamento aleatório máximo, em Å.
# Formato: índice: deslocamento_máximo
#
# Exemplo abaixo:
#   átomo 152 -> deslocamento aleatório máximo 0.0 Å
#   átomo 441 -> deslocamento aleatório máximo 0.1 Å
#   átomo 442 -> deslocamento aleatório máximo 0.1 Å
IND_INI = {
    0: 0.1
}

# Índices correspondentes no final.cif.
# Esses índices servem como ALVO de interpolação.
# Nas estruturas geradas, os átomos continuam nos índices de IND_INI.
#
# Use o mesmo formato: índice_final: deslocamento_máximo
# Para cada par IND_INI -> IND_FIN, o deslocamento definido aqui
# precisa ser igual ao deslocamento definido em IND_INI.
IND_FIN = {
    0: 0.1
}

N_LAMBDA = 21
N_RANDOM_PER_LAMBDA = 200

RANDOM_SEED = 123

# Mantido apenas para compatibilidade/documentação.
# O código agora usa os deslocamentos por átomo definidos em IND_INI/IND_FIN.
RANDOM_DISPLACEMENT_MAX = None

DEVICE = None

# Energia retornada pelo CHGNet pré-treinado é tratada como energia por átomo
CHGNET_ENERGY_IS_PER_ATOM = True


# ============================================================
# Filtro de distância mínima
# ============================================================
#
# CONSTRAINT_TYPE controla como a distância mínima será aplicada.
#
# Opções:
#
#   "default"
#       Usa somente MIN_DISTANCE_ALLOWED para qualquer par de átomos.
#
#   "global"
#       Usa regras por tipo químico, por exemplo O-O, O-H, C-O.
#       Se um par não estiver definido em ELEMENT_PAIR_DISTANCE_CONSTRAINTS,
#       usa MIN_DISTANCE_ALLOWED.
#
#   "element"
#       Usa regras por par de índices, por exemplo (1, 3).
#       Se um par de índices não estiver definido em INDEX_PAIR_DISTANCE_CONSTRAINTS,
#       usa MIN_DISTANCE_ALLOWED.
#
#   "both"
#       Usa primeiro as regras por par de índices.
#       Se o par de índices não estiver definido, usa regras por tipo químico.
#       Se o tipo químico também não estiver definido, usa MIN_DISTANCE_ALLOWED.
#
# Prioridade em "both":
#
#   1. INDEX_PAIR_DISTANCE_CONSTRAINTS
#   2. ELEMENT_PAIR_DISTANCE_CONSTRAINTS
#   3. MIN_DISTANCE_ALLOWED
#
# Exemplo:
#   INDEX_PAIR_DISTANCE_CONSTRAINTS = {(1, 3): 1.2}
#   ELEMENT_PAIR_DISTANCE_CONSTRAINTS = {("O", "O"): 1.4}
#
# Se os átomos 1 e 3 forem O-O, para esse par específico vale 1.2 Å,
# não 1.4 Å.

# Para caminhos reativos, "chemistry" é o modo recomendado:
#   prioridade: par de índices > par químico > limite baseado em raios covalentes.
# Isso evita que um cutoff global (ex.: 1.2 Å) proíba ligações normais como C-H.
#CONSTRAINT_TYPE = "default"
CONSTRAINT_TYPE = "chemistry"
# CONSTRAINT_TYPE = "element"
# CONSTRAINT_TYPE = "both"

# Valor padrão: distância mínima somente para pares entre
# átomo móvel e qualquer outro átomo do sistema.
# Pares fixo-fixo NÃO são filtrados, porque a rede cristalina pode ter
# ligações normais menores que este valor.
MIN_DISTANCE_ALLOWED = 1.2

# Distância mínima especial somente para pares internos entre os átomos móveis
# listados em IND_INI.
# Exemplo: se IND_INI = {152: 0.0, 441: 0.1, 442: 0.1},
# então os pares 152-441, 152-442 e 441-442 usam este valor.
# Pares entre átomo móvel e qualquer outro átomo do sistema continuam usando
# MIN_DISTANCE_ALLOWED ou as regras CONSTRAINT_TYPE.
MIN_DISTANCE_ALLOWED_IMAGES = 1.0

# Em CONSTRAINT_TYPE = "chemistry", o cutoff de colisão de fallback é
# COVALENT_COLLISION_SCALE * (r_cov(i) + r_cov(j)).
# O objetivo é detectar sobreposição atômica, NÃO impedir formação de ligações.
COVALENT_COLLISION_SCALE = 0.65
COVALENT_COLLISION_MIN_A = 0.35

# Se True, pares móvel-móvel também usam a regra química no modo "chemistry".
# Isso é importante em reações em que ligações internas podem formar/quebrar.
CHEMISTRY_RULE_FOR_MOBILE_MOBILE = True

# Regras por tipo atômico.
# A ordem não importa: ("O", "H") é tratado igual a ("H", "O").
ELEMENT_PAIR_DISTANCE_CONSTRAINTS = {
#    ("O", "O"): 1.40,
#    ("O", "H"): 0.90,
#    ("H", "H"): 0.60,
#    ("C", "O"): 1.00,
#    ("C", "H"): 0.80,
#    ("C", "C"): 1.10,
#    ("C", "O"): 1.10,
}

# Regras por par de índices.
# Os índices são zero-based, iguais ao Python.
#
# Exemplo:
#   (1, 3): 1.20
#
# significa:
#   distância mínima entre átomo 1 e átomo 3 = 1.20 Å
#
# A ordem não importa: (1, 3) é tratado igual a (3, 1).
INDEX_PAIR_DISTANCE_CONSTRAINTS = {
    # (1, 3): 1.20,
    # (36, 90): 1.10,
    # (90, 91): 1.20,
}




# ============================================================
# Controle de interpolação
# ============================================================

FIX_SUBSTRATE = True
PERTURB_ENDPOINTS = False
SAVE_BEST_CIFS = True


# ============================================================
# NOVO MÉTODO: busca estocástica iterativa + clustering + caminho contínuo
# ============================================================
#
# Ideia:
#   1. começa pela interpolação linear entre initial e final;
#   2. em cada lambda, gera uma população ao redor da imagem corrente;
#   3. agrupa as estruturas por similaridade estrutural usando k-medoids;
#   4. mantém representantes físicos de cada cluster (medoid + menor energia);
#   5. escolhe GLOBALMENTE uma sequência de representantes ao longo de lambda,
#      minimizando energia + descontinuidade entre imagens vizinhas;
#   6. reduz progressivamente a amplitude do ruído (annealing);
#   7. repete até ΔR e ΔE ficarem abaixo das tolerâncias.
#
# Isto é uma busca de caminho estocástica assistida por clustering.
# Não é NEB por si só. Um CI-NEB verdadeiro pode ser executado ao final
# com RUN_FINAL_CI_NEB = True.

MAX_OUTER_ITERATIONS = 4
MIN_OUTER_ITERATIONS = 2
CONSECUTIVE_CONVERGED_ITERATIONS = 2

# Annealing: deslocamento efetivo = deslocamento definido em IND_INI * noise_scale.
ANNEAL_DECAY = 0.70
ANNEAL_MIN_SCALE = 0.02

# Critérios científicos de convergência do caminho.
CONVERGENCE_RMSD_A = 0.010       # Å, máximo RMSD móvel entre ciclos
CONVERGENCE_ENERGY_EV = 0.010    # eV, maior mudança de energia entre ciclos
CONVERGENCE_MAX_NOISE_SCALE = 0.20

# Clustering por k-medoids, implementado apenas com NumPy.
N_CLUSTERS_PER_LAMBDA = 4
KMEDOIDS_MAX_ITER = 100
REPRESENTATIVES_PER_CLUSTER = 2  # 1=medoid; 2=medoid + menor energia
DESCRIPTOR_NEAREST_FIXED = 6

# Seleção global do caminho por programação dinâmica.
# Custo = ENERGY_WEIGHT*(E - menor E do lambda) + CONTINUITY_WEIGHT*RMSD².
PATH_ENERGY_WEIGHT = 1.0
PATH_CONTINUITY_WEIGHT_EV_PER_A2 = 2.0

# Inclui a própria imagem corrente entre os candidatos de cada ciclo.
INCLUDE_REFERENCE_AS_CANDIDATE = True

# Relaxar a sequência selecionada em TODA iteração é mais fiel à ideia
# relax -> reamostrar -> relax, mas é muito mais caro. False é recomendado
# para exploração; a relaxação local final ainda usa OPT_NEIG.
RELAX_SELECTED_EACH_ITERATION = False
RELAX_ENDPOINTS = False


# Tratamento de relaxações locais que terminam em geometria inválida.
# "backtrack": tenta recuar ao longo do deslocamento FIRE até achar a maior
# fração válida; se não achar, reverte para a estrutura pré-relaxação.
# "revert": reverte diretamente.
# "error": comportamento antigo, aborta o cálculo.
INVALID_RELAXATION_POLICY = "backtrack"
RELAX_BACKTRACK_FACTORS = (0.75, 0.50, 0.25, 0.125, 0.0625)

# Amostragem adaptativa: se quase todos os trials forem rejeitados por distância,
# tenta novamente com ruído local menor.
ADAPTIVE_SAMPLING = True
ADAPTIVE_MIN_RANDOM_ACCEPTED = 20
ADAPTIVE_MAX_RETRIES = 4
ADAPTIVE_NOISE_SHRINK = 0.50

# Arquivos adicionais do novo método.
CLUSTER_REPRESENTATIVES_CSV = "cluster_representatives.csv"
ITERATION_HISTORY_CSV = "path_iteration_history.csv"
ITERATION_PATH_XYZ = "path_iterations.xyz"


# ============================================================
# CI-NEB verdadeiro opcional após a busca estocástica
# ============================================================
# Se True, usa o caminho final do clustering como chute inicial para ASE NEB.
# As forças são fornecidas por CHGNet.
RUN_FINAL_CI_NEB = False
FINAL_NEB_CLIMB = True
FINAL_NEB_K = 0.10
FINAL_NEB_FMAX = 0.05       # eV/Å
FINAL_NEB_STEPS = 500
FINAL_NEB_RELAX_NEIGHBORS = True
FINAL_NEB_LOGFILE = "final_cineb.log"
FINAL_NEB_XYZ = "final_cineb_path.xyz"
FINAL_NEB_CSV = "final_cineb_path.csv"


# ============================================================
# Otimização local opcional do caminho selecionado
# ============================================================
#
# No método novo, OPT_NEIG controla a relaxação local das imagens escolhidas
# pelo algoritmo global. Com RELAX_SELECTED_EACH_ITERATION = False, essa
# relaxação é feita uma vez no caminho final. Com True, ela também ocorre
# em cada ciclo externo antes do teste de convergência.
#
# A função de relaxação abaixo é a mesma lógica física do neb6.py: escolhe
# vizinhos dentro de RADIUS_OPT e respeita OPT_MODE.

OPT_NEIG = True

# Modo de otimização local.
#
# Opções:
#
#   "neighbors_only"
#       Mantém os átomos móveis IND_INI fixos.
#       Otimiza somente os vizinhos dentro de RADIUS_OPT.
#
#   "mobile_and_neighbors"
#       Otimiza átomos móveis + vizinhos dentro de RADIUS_OPT.
#       Atenção: o centro de massa dos átomos móveis pode sair do lambda.
#
#   "mobile_com_fixed_and_neighbors"
#       Otimiza átomos móveis + vizinhos, mas recentraliza os átomos móveis
#       após cada passo para preservar o centro de massa inicial do grupo móvel.
#       Recomendado quando você quer relaxar orientação/comprimentos internos
#       do CO2 sem deixar o CO2 escapar da coordenada de reação.
#
OPT_MODE = "mobile_com_fixed_and_neighbors"

RADIUS_OPT = 3.5  # Å
OPT_FMAX = 0.05  # eV/Å
OPT_STEPS = 200
OPT_LOGFILE = None  # use '-' para imprimir o otimizador na tela


# ============================================================
# Controle do cálculo termoquímico DeltaG
# ============================================================

CALCULATE_THERMO = True

TEMPERATURE_K = 298.15

# Para os best_cifs gerados por este método, os átomos móveis continuam
# nos índices IND_INI. Portanto, por padrão, vibramos IND_INI.
#
# Como IND_INI agora é um dicionário, pegamos as chaves.
# Se você quiser definir manualmente, pode substituir por uma lista, por exemplo:
# THERMO_INDICES = [152, 441, 442]
THERMO_INDICES = list(IND_INI.keys()) if isinstance(IND_INI, dict) else IND_INI.copy()

# Se quiser incluir átomos da superfície próximos ao sítio ativo:
# THERMO_INDICES = sorted(set(THERMO_INDICES + [10, 11, 12, 13]))

REMOVE_IMAGINARY_MODES = True

# Remove modos reais muito moles, normalmente ruído numérico.
MIN_REAL_MODE_EV = 1.0e-3

# Tolerância para identificar modo imaginário
IMAG_TOL_EV = 1.0e-4

# Se True, apaga arquivos antigos de vibração antes de recalcular
OVERWRITE_VIBRATIONS = True


# ============================================================
# Parâmetros GPAW / DFT
# Usados somente se CODE_USED = "GPAW"
# ============================================================

GPAW_XC = "PBE"

# Modo plane-wave
GPAW_PW_CUTOFF = 450  # eV

# Para slab grande, comece com (1, 1, 1).
# Para célula menor, teste (2, 2, 1) ou (3, 3, 1).
GPAW_KPTS = (1, 1, 1)

GPAW_SMEARING = 0.05  # eV

GPAW_CONVERGENCE = {
    "energy": 1e-5,
    "density": 1e-4,
    "eigenstates": 1e-8,
}

# Salvar arquivos .gpw das estruturas principais?
GPAW_SAVE_GPW = False

# Use None para padrão do GPAW.
# Exemplo: GPAW_PARALLEL = {"domain": 1}
GPAW_PARALLEL = None


# ============================================================
# Funções auxiliares do método
# ============================================================

def normalize_pair_key(a, b):
    """
    Normaliza um par para que a ordem não importe.

    Exemplo:
        ("O", "H") e ("H", "O") viram a mesma chave.
        (1, 3) e (3, 1) viram a mesma chave.
    """
    return tuple(sorted((a, b)))


def normalize_element_constraints(constraints):
    """
    Normaliza dicionário de restrições por elemento.
    """
    normalized = {}

    for key, value in constraints.items():
        if len(key) != 2:
            raise ValueError(
                f"Chave inválida em ELEMENT_PAIR_DISTANCE_CONSTRAINTS: {key}. "
                "Use pares como ('O', 'O') ou ('O', 'H')."
            )

        e1 = str(key[0])
        e2 = str(key[1])
        normalized[normalize_pair_key(e1, e2)] = float(value)

    return normalized


def normalize_index_constraints(constraints):
    """
    Normaliza dicionário de restrições por índice.
    """
    normalized = {}

    for key, value in constraints.items():
        if len(key) != 2:
            raise ValueError(
                f"Chave inválida em INDEX_PAIR_DISTANCE_CONSTRAINTS: {key}. "
                "Use pares como (1, 3)."
            )

        i = int(key[0])
        j = int(key[1])

        if i == j:
            raise ValueError(
                f"Restrição inválida para o mesmo átomo: ({i}, {j})."
            )

        normalized[normalize_pair_key(i, j)] = float(value)

    return normalized


def check_constraint_type():
    allowed = ["default", "global", "element", "both", "chemistry"]

    if CONSTRAINT_TYPE.lower() not in allowed:
        raise ValueError(
            f"CONSTRAINT_TYPE precisa ser um destes: {allowed}. "
            f"Valor atual: {CONSTRAINT_TYPE}"
        )


def covalent_collision_distance(structure, i, j):
    """Cutoff curto baseado em raios covalentes, usado apenas como filtro de colisão."""
    e1 = str(structure[i].specie)
    e2 = str(structure[j].specie)

    try:
        z1 = atomic_numbers[e1]
        z2 = atomic_numbers[e2]
        r1 = float(covalent_radii[z1])
        r2 = float(covalent_radii[z2])
        cutoff = float(COVALENT_COLLISION_SCALE) * (r1 + r2)
        cutoff = max(float(COVALENT_COLLISION_MIN_A), cutoff)
        return cutoff
    except Exception:
        # Fallback conservador para elemento desconhecido na tabela ASE.
        return min(float(MIN_DISTANCE_ALLOWED), 0.8)


def get_min_allowed_distance_for_pair(structure, i, j):
    """
    Retorna a distância mínima permitida para o par i-j.

    chemistry:
        1) INDEX_PAIR_DISTANCE_CONSTRAINTS
        2) ELEMENT_PAIR_DISTANCE_CONSTRAINTS
        3) cutoff de colisão baseado em raios covalentes

    Os modos antigos permanecem disponíveis.
    """
    ctype = CONSTRAINT_TYPE.lower()

    element_constraints = normalize_element_constraints(
        ELEMENT_PAIR_DISTANCE_CONSTRAINTS
    )
    index_constraints = normalize_index_constraints(
        INDEX_PAIR_DISTANCE_CONSTRAINTS
    )

    default_distance = float(MIN_DISTANCE_ALLOWED)
    index_key = normalize_pair_key(int(i), int(j))

    element_i = str(structure[i].specie)
    element_j = str(structure[j].specie)
    element_key = normalize_pair_key(element_i, element_j)

    if ctype == "default":
        return default_distance, "default"

    if ctype == "global":
        if element_key in element_constraints:
            return element_constraints[element_key], f"global:{element_key}"
        return default_distance, "default"

    if ctype == "element":
        if index_key in index_constraints:
            return index_constraints[index_key], f"element:{index_key}"
        return default_distance, "default"

    if ctype == "both":
        if index_key in index_constraints:
            return index_constraints[index_key], f"element:{index_key}"
        if element_key in element_constraints:
            return element_constraints[element_key], f"global:{element_key}"
        return default_distance, "default"

    if ctype == "chemistry":
        if index_key in index_constraints:
            return index_constraints[index_key], f"element:{index_key}"
        if element_key in element_constraints:
            return element_constraints[element_key], f"global:{element_key}"
        dmin = covalent_collision_distance(structure, i, j)
        return dmin, f"covalent:{element_key}"

    raise ValueError(f"CONSTRAINT_TYPE inválido: {CONSTRAINT_TYPE}")


def get_distance_rule_for_pair(structure, i, j, mobile_indices=None):
    """Decide qual regra de distância aplicar a um par envolvendo átomos móveis."""
    if mobile_indices is None:
        return get_min_allowed_distance_for_pair(structure, i, j)

    mobile_set = set(int(x) for x in mobile_indices)
    i_mobile = int(i) in mobile_set
    j_mobile = int(j) in mobile_set

    if i_mobile and j_mobile:
        if CONSTRAINT_TYPE.lower() == "chemistry" and CHEMISTRY_RULE_FOR_MOBILE_MOBILE:
            return get_min_allowed_distance_for_pair(structure, i, j)
        return float(MIN_DISTANCE_ALLOWED_IMAGES), "mobile_mobile"

    if i_mobile or j_mobile:
        return get_min_allowed_distance_for_pair(structure, i, j)

    return None, "fixed_fixed_ignored"

def has_bad_distances(structure: Structure, mobile_indices=None, verbose=False):
    """
    Verifica se existe algum par envolvendo os átomos móveis com distância
    menor que a distância mínima permitida.

    Importante para sistemas periódicos:
      - usa structure.get_distance(i, j), que considera a imagem mínima PBC.
      - pares internos dos átomos móveis usam MIN_DISTANCE_ALLOWED_IMAGES.
      - pares móvel-fixo usam MIN_DISTANCE_ALLOWED ou regras específicas.
      - pares fixo-fixo são ignorados.
    """

    n = len(structure)

    for i in range(n):
        for j in range(i + 1, n):
            min_allowed, rule_used = get_distance_rule_for_pair(
                structure=structure,
                i=i,
                j=j,
                mobile_indices=mobile_indices,
            )

            if min_allowed is None:
                continue

            dist = float(structure.get_distance(i, j))

            if dist < min_allowed:
                if verbose:
                    print(
                        "  Rejeitada por distância curta: "
                        f"i={i} ({structure[i].specie}), "
                        f"j={j} ({structure[j].specie}), "
                        f"d_PBC={dist:.4f} Å, "
                        f"mínimo={min_allowed:.4f} Å, "
                        f"regra={rule_used}"
                    )

                return True

    return False


def print_distance_filter_settings():
    """Imprime resumo do filtro de distância usado."""
    print("\nFiltro de distância mínima:")
    print(f"  CONSTRAINT_TYPE = {CONSTRAINT_TYPE}")
    print(f"  MIN_DISTANCE_ALLOWED = {MIN_DISTANCE_ALLOWED:.4f} Å")
    print(f"  MIN_DISTANCE_ALLOWED_IMAGES = {MIN_DISTANCE_ALLOWED_IMAGES:.4f} Å")
    print("  Observação: pares fixo-fixo são ignorados pelo filtro de distância.")
    print("  O filtro só é aplicado a pares móvel-móvel e móvel-fixo.")

    if CONSTRAINT_TYPE.lower() == "chemistry":
        print(f"  COVALENT_COLLISION_SCALE = {COVALENT_COLLISION_SCALE:.4f}")
        print(f"  COVALENT_COLLISION_MIN_A = {COVALENT_COLLISION_MIN_A:.4f} Å")
        print("  Prioridade chemistry: índice > elemento > raios covalentes")

    if CONSTRAINT_TYPE.lower() in ["global", "both", "chemistry"]:
        print("  Restrições por tipo químico:")
        if len(ELEMENT_PAIR_DISTANCE_CONSTRAINTS) == 0:
            print("    nenhuma")
        else:
            for key, value in ELEMENT_PAIR_DISTANCE_CONSTRAINTS.items():
                print(f"    {key[0]}-{key[1]}: {value:.4f} Å")

    if CONSTRAINT_TYPE.lower() in ["element", "both", "chemistry"]:
        print("  Restrições por par de índices:")
        if len(INDEX_PAIR_DISTANCE_CONSTRAINTS) == 0:
            print("    nenhuma")
        else:
            for key, value in INDEX_PAIR_DISTANCE_CONSTRAINTS.items():
                print(f"    {key[0]}-{key[1]}: {value:.4f} Å")


def check_code_used():
    allowed = ["CHGNET", "GPAW"]
    if CODE_USED.upper() not in allowed:
        raise ValueError(
            f"CODE_USED precisa ser um destes: {allowed}. "
            f"Valor atual: {CODE_USED}"
        )


def parse_index_displacement_map(name, value):
    """
    Converte IND_INI/IND_FIN para duas listas:
      1. índices
      2. deslocamentos máximos por índice, em Å

    Aceita dois formatos:
      - dicionário: {152: 0.0, 441: 0.1}
      - lista antiga: [152, 441], usando RANDOM_DISPLACEMENT_MAX para todos

    O formato recomendado é o dicionário.
    """

    if isinstance(value, dict):
        if len(value) == 0:
            raise ValueError(f"{name} não pode estar vazio.")

        indices = []
        displacements = []

        for idx, disp in value.items():
            idx = int(idx)
            disp = float(disp)

            if disp < 0.0:
                raise ValueError(
                    f"Deslocamento inválido em {name}[{idx}] = {disp}. "
                    "Use valor maior ou igual a zero."
                )

            indices.append(idx)
            displacements.append(disp)

        return indices, np.array(displacements, dtype=float)

    # Compatibilidade com o formato antigo: IND_INI = [152, 441, 442]
    indices = [int(x) for x in value]

    if RANDOM_DISPLACEMENT_MAX is None:
        raise ValueError(
            f"{name} está no formato antigo de lista, mas RANDOM_DISPLACEMENT_MAX = None.\n"
            "Use o formato novo, por exemplo: {152: 0.0, 441: 0.1, 442: 0.1}."
        )

    displacements = np.full(
        len(indices),
        float(RANDOM_DISPLACEMENT_MAX),
        dtype=float,
    )

    return indices, displacements


def prepare_mobile_indices_and_displacements(ind_ini_raw, ind_fin_raw):
    """
    Prepara os índices móveis e os deslocamentos aleatórios máximos.

    Retorna:
      ind_ini_list
      ind_fin_list
      random_displacement_max_per_atom

    Como as estruturas geradas mantêm os átomos móveis nos índices IND_INI,
    o deslocamento usado na prática é associado a cada par IND_INI -> IND_FIN.
    Por segurança, este código exige que o deslocamento informado em IND_INI
    seja igual ao deslocamento informado em IND_FIN para o par correspondente.
    """

    ind_ini_list, disp_ini = parse_index_displacement_map("IND_INI", ind_ini_raw)
    ind_fin_list, disp_fin = parse_index_displacement_map("IND_FIN", ind_fin_raw)

    if len(ind_ini_list) != len(ind_fin_list):
        raise ValueError(
            "IND_INI e IND_FIN precisam ter o mesmo tamanho.\n"
            f"IND_INI tem {len(ind_ini_list)} índices, "
            f"IND_FIN tem {len(ind_fin_list)} índices."
        )

    if not np.allclose(disp_ini, disp_fin):
        msg = [
            "Os deslocamentos definidos em IND_INI e IND_FIN precisam bater par a par.",
            "Pares encontrados:",
        ]

        for i_ini, i_fin, d_ini, d_fin in zip(
            ind_ini_list, ind_fin_list, disp_ini, disp_fin
        ):
            msg.append(
                f"  initial[{i_ini}] -> final[{i_fin}]: "
                f"IND_INI={d_ini}, IND_FIN={d_fin}"
            )

        raise ValueError("\n".join(msg))

    return ind_ini_list, ind_fin_list, disp_ini


def check_indices(initial: Structure, final: Structure, ind_ini, ind_fin):
    if len(ind_ini) != len(ind_fin):
        raise ValueError(
            "IND_INI e IND_FIN precisam ter o mesmo tamanho.\n"
            f"IND_INI tem {len(ind_ini)} índices, IND_FIN tem {len(ind_fin)} índices."
        )

    if len(ind_ini) == 0:
        raise ValueError("IND_INI e IND_FIN não podem estar vazios.")

    for idx in ind_ini:
        if idx < 0 or idx >= len(initial):
            raise IndexError(
                f"Índice {idx} em IND_INI está fora do intervalo do initial.cif, "
                f"que tem {len(initial)} átomos."
            )

    for idx in ind_fin:
        if idx < 0 or idx >= len(final):
            raise IndexError(
                f"Índice {idx} em IND_FIN está fora do intervalo do final.cif, "
                f"que tem {len(final)} átomos."
            )

    for i_ini, i_fin in zip(ind_ini, ind_fin):
        sp_ini = str(initial[i_ini].specie)
        sp_fin = str(final[i_fin].specie)

        if sp_ini != sp_fin:
            raise ValueError(
                "Espécies incompatíveis no mapeamento IND_INI -> IND_FIN:\n"
                f"  initial[{i_ini}] = {sp_ini}\n"
                f"  final[{i_fin}] = {sp_fin}\n"
                "Cada átomo móvel precisa interpolar para um átomo da mesma espécie."
            )



def make_trial_structure(
    initial,
    final,
    ind_ini,
    ind_fin,
    random_displacement_max_per_atom,
    lam,
    rng,
):
    initial_coords = initial.cart_coords
    final_coords = final.cart_coords

    trial_coords = initial_coords.copy()

    ind_ini = np.array(ind_ini, dtype=int)
    ind_fin = np.array(ind_fin, dtype=int)
    random_displacement_max_per_atom = np.array(
        random_displacement_max_per_atom,
        dtype=float,
    )

    if random_displacement_max_per_atom.shape != (len(ind_ini),):
        raise ValueError(
            "random_displacement_max_per_atom precisa ter o mesmo tamanho de IND_INI."
        )

    coords_ini_mobile = initial_coords[ind_ini]
    coords_fin_mobile = final_coords[ind_fin]

    interp_mobile = (
        (1.0 - lam) * coords_ini_mobile
        + lam * coords_fin_mobile
    )

    add_noise = True

    if not PERTURB_ENDPOINTS:
        if np.isclose(lam, 0.0) or np.isclose(lam, 1.0):
            add_noise = False

    if add_noise:
        # Cada átomo móvel recebe seu próprio limite de deslocamento.
        # Exemplo: [0.0, 0.1, 0.1] gera deslocamento zero para o primeiro
        # átomo e deslocamentos aleatórios entre -0.1 e +0.1 Å para os outros.
        max_disp = random_displacement_max_per_atom[:, None]

        random_disp = rng.uniform(
            low=-max_disp,
            high=max_disp,
            size=interp_mobile.shape,
        )
        interp_mobile = interp_mobile + random_disp

    # Mesmo quando o alvo vem de IND_FIN, a estrutura gerada mantém
    # os átomos móveis nos índices IND_INI.
    trial_coords[ind_ini] = interp_mobile

    if not FIX_SUBSTRATE:
        raise NotImplementedError(
            "Neste modo com IND_INI/IND_FIN diferentes, recomenda-se FIX_SUBSTRATE = True."
        )

    trial = Structure(
        lattice=initial.lattice,
        species=initial.species,
        coords=trial_coords,
        coords_are_cartesian=True,
        site_properties=initial.site_properties,
    )

    return trial




def make_reference_path(initial, final, ind_ini, ind_fin, n_lambda):
    """Cria a string inicial determinística por interpolação dos átomos móveis."""
    lambdas = np.linspace(0.0, 1.0, int(n_lambda))
    zero_disp = np.zeros(len(ind_ini), dtype=float)
    dummy_rng = np.random.default_rng(0)

    path = []
    for lam in lambdas:
        structure = make_trial_structure(
            initial=initial,
            final=final,
            ind_ini=ind_ini,
            ind_fin=ind_fin,
            random_displacement_max_per_atom=zero_disp,
            lam=float(lam),
            rng=dummy_rng,
        )
        path.append(structure)

    return lambdas, path


def make_trial_around_reference(
    reference,
    mobile_indices,
    base_displacements,
    noise_scale,
    rng,
    perturb=True,
):
    """Perturba somente os átomos móveis ao redor da imagem corrente do caminho."""
    mobile = np.array(mobile_indices, dtype=int)
    base_displacements = np.asarray(base_displacements, dtype=float)

    if base_displacements.shape != (len(mobile),):
        raise ValueError("base_displacements incompatível com mobile_indices.")

    coords = reference.cart_coords.copy()

    if perturb and float(noise_scale) > 0.0:
        max_disp = (base_displacements * float(noise_scale))[:, None]
        random_disp = rng.uniform(
            low=-max_disp,
            high=max_disp,
            size=(len(mobile), 3),
        )
        coords[mobile] += random_disp

    return Structure(
        lattice=reference.lattice,
        species=reference.species,
        coords=coords,
        coords_are_cartesian=True,
        site_properties=reference.site_properties,
    )


def structural_descriptor(structure, mobile_indices, nearest_fixed=6):
    """
    Descritor genérico, periódico e de tamanho fixo para clustering.

    Componentes:
      - seno/cosseno das coordenadas fracionárias de cada átomo móvel;
      - distâncias internas móvel-móvel;
      - menores distâncias de cada átomo móvel aos átomos fixos.

    O clustering NÃO usa a energia; portanto as famílias são estruturais.
    """
    mobile = [int(i) for i in mobile_indices]
    mobile_set = set(mobile)
    fixed = [i for i in range(len(structure)) if i not in mobile_set]

    feat = []

    frac = np.mod(structure.frac_coords[mobile], 1.0)
    for f in frac:
        for x in f:
            angle = 2.0 * np.pi * float(x)
            feat.extend([np.sin(angle), np.cos(angle)])

    for a in range(len(mobile)):
        for b in range(a + 1, len(mobile)):
            feat.append(float(structure.get_distance(mobile[a], mobile[b])))

    n_near = max(0, int(nearest_fixed))
    if n_near > 0:
        for i in mobile:
            dists = sorted(float(structure.get_distance(i, j)) for j in fixed)
            chosen = dists[:n_near]
            if len(chosen) < n_near:
                chosen = chosen + [999.0] * (n_near - len(chosen))
            feat.extend(chosen)

    return np.asarray(feat, dtype=float)


def standardize_descriptor_matrix(x):
    x = np.asarray(x, dtype=float)
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean) / std


def pairwise_euclidean_matrix(x):
    x = np.asarray(x, dtype=float)
    diff = x[:, None, :] - x[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def k_medoids_labels(x, k, energies=None, max_iter=100):
    """
    K-medoids simples (PAM-like), determinístico.

    Inicialização puramente estrutural:
      - primeiro medoid = ponto mais próximo da média dos descritores;
      - demais = pontos mais distantes do conjunto de medoids atual.

    O argumento energies é mantido apenas por compatibilidade interna,
    mas não entra na formação dos clusters.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)

    if n == 0:
        raise ValueError("k_medoids_labels recebeu conjunto vazio.")

    k = max(1, min(int(k), n))
    dmat = pairwise_euclidean_matrix(x)

    center = np.mean(x, axis=0)
    first = int(np.argmin(np.linalg.norm(x - center, axis=1)))

    medoids = [first]

    while len(medoids) < k:
        remaining = [i for i in range(n) if i not in medoids]
        if not remaining:
            break
        min_d = np.min(dmat[np.ix_(remaining, medoids)], axis=1)
        next_idx = remaining[int(np.argmax(min_d))]
        medoids.append(int(next_idx))

    medoids = np.asarray(medoids, dtype=int)

    for _ in range(int(max_iter)):
        labels = np.argmin(dmat[:, medoids], axis=1)
        new_medoids = []
        used = set()

        for c in range(len(medoids)):
            members = np.where(labels == c)[0]

            if len(members) == 0:
                remaining = [i for i in range(n) if i not in used]
                if not remaining:
                    new_medoids.append(int(medoids[c]))
                    continue
                if used:
                    used_list = sorted(used)
                    min_d = np.min(dmat[np.ix_(remaining, used_list)], axis=1)
                    chosen = remaining[int(np.argmax(min_d))]
                else:
                    chosen = remaining[0]
                new_medoids.append(int(chosen))
                used.add(int(chosen))
                continue

            intra = dmat[np.ix_(members, members)]
            costs = np.sum(intra, axis=1)
            order = np.argsort(costs)

            chosen = None
            for oi in order:
                candidate = int(members[int(oi)])
                if candidate not in used:
                    chosen = candidate
                    break
            if chosen is None:
                chosen = int(members[int(order[0])])

            new_medoids.append(chosen)
            used.add(chosen)

        new_medoids = np.asarray(new_medoids, dtype=int)
        if np.array_equal(new_medoids, medoids):
            break
        medoids = new_medoids

    labels = np.argmin(dmat[:, medoids], axis=1)
    return labels.astype(int), medoids.astype(int), dmat


def cluster_candidates(candidates, n_clusters):
    """Agrupa candidatos e retorna medoid + mínimo de energia por cluster."""
    if len(candidates) == 0:
        raise ValueError("Não há candidatos para clusterizar.")

    descriptors = np.vstack([c["descriptor"] for c in candidates])
    x = standardize_descriptor_matrix(descriptors)
    energies = np.asarray([c["energy_total_CHGNet_eV"] for c in candidates])

    labels, medoid_indices, _ = k_medoids_labels(
        x,
        k=min(int(n_clusters), len(candidates)),
        energies=energies,
        max_iter=KMEDOIDS_MAX_ITER,
    )

    for i, c in enumerate(candidates):
        c["cluster_id"] = int(labels[i])
        c["is_cluster_representative"] = False
        c["representative_type"] = ""

    representatives = []
    n_found = int(np.max(labels)) + 1

    for cluster_id in range(n_found):
        members = np.where(labels == cluster_id)[0]
        if len(members) == 0:
            continue

        medoid_global = int(medoid_indices[cluster_id])
        energy_global = int(members[np.argmin(energies[members])])

        chosen = [(medoid_global, "medoid")]
        if int(REPRESENTATIVES_PER_CLUSTER) >= 2:
            chosen.append((energy_global, "lowest_energy"))

        seen = set()
        for idx, rep_type in chosen:
            if idx in seen:
                continue
            seen.add(idx)
            rep = candidates[idx]
            rep["is_cluster_representative"] = True
            if rep["representative_type"]:
                rep["representative_type"] += "+" + rep_type
            else:
                rep["representative_type"] = rep_type
            representatives.append(rep)

    return representatives


def mobile_rmsd_pbc(structure_a, structure_b, mobile_indices):
    """RMSD dos átomos móveis usando deslocamento mínimo periódico."""
    if len(structure_a) != len(structure_b):
        raise ValueError("Estruturas com números de átomos diferentes.")

    if not np.allclose(structure_a.lattice.matrix, structure_b.lattice.matrix):
        raise ValueError("mobile_rmsd_pbc requer a mesma rede nas duas estruturas.")

    idx = np.asarray(mobile_indices, dtype=int)
    fa = structure_a.frac_coords[idx]
    fb = structure_b.frac_coords[idx]
    df = fb - fa
    df -= np.round(df)
    dc = np.dot(df, structure_a.lattice.matrix)
    return float(np.sqrt(np.mean(np.sum(dc * dc, axis=1))))


def select_continuous_path(candidate_lists, mobile_indices):
    """
    Programação dinâmica para selecionar uma sequência globalmente contínua.

    O custo de nó é a energia acima do melhor candidato daquele lambda.
    O custo de transição é proporcional ao RMSD² dos átomos móveis.
    """
    if any(len(cands) == 0 for cands in candidate_lists):
        raise RuntimeError("Existe lambda sem representante de cluster.")

    n_lambda = len(candidate_lists)
    dp = []
    parent = []

    local_min_energies = [
        min(c["energy_total_CHGNet_eV"] for c in cands)
        for cands in candidate_lists
    ]

    first_costs = np.array([
        PATH_ENERGY_WEIGHT *
        (c["energy_total_CHGNet_eV"] - local_min_energies[0])
        for c in candidate_lists[0]
    ], dtype=float)
    dp.append(first_costs)
    parent.append(np.full(len(first_costs), -1, dtype=int))

    for i in range(1, n_lambda):
        current = candidate_lists[i]
        previous = candidate_lists[i - 1]
        costs = np.full(len(current), np.inf, dtype=float)
        pars = np.full(len(current), -1, dtype=int)

        for j, curr in enumerate(current):
            node_cost = PATH_ENERGY_WEIGHT * (
                curr["energy_total_CHGNet_eV"] - local_min_energies[i]
            )

            for p, prev in enumerate(previous):
                rmsd = mobile_rmsd_pbc(
                    prev["structure"], curr["structure"], mobile_indices
                )
                transition = PATH_CONTINUITY_WEIGHT_EV_PER_A2 * rmsd * rmsd
                total = dp[i - 1][p] + transition + node_cost
                if total < costs[j]:
                    costs[j] = total
                    pars[j] = p

        dp.append(costs)
        parent.append(pars)

    last = int(np.argmin(dp[-1]))
    selected_indices = [last]

    for i in range(n_lambda - 1, 0, -1):
        last = int(parent[i][last])
        selected_indices.append(last)

    selected_indices.reverse()

    selected = []
    for i, j in enumerate(selected_indices):
        selected.append(candidate_lists[i][j])

    return selected, float(np.min(dp[-1]))


def compute_path_delta(previous_path, current_path, previous_energies, current_energies, mobile_indices):
    if previous_path is None or previous_energies is None:
        return np.nan, np.nan

    dr = max(
        mobile_rmsd_pbc(a, b, mobile_indices)
        for a, b in zip(previous_path, current_path)
    )
    de = max(
        abs(float(a) - float(b))
        for a, b in zip(previous_energies, current_energies)
    )
    return float(dr), float(de)


def interpolate_structures_pbc(start_structure, end_structure, alpha):
    """Interpola start->end usando o deslocamento fracionário mínimo sob PBC."""
    alpha = float(alpha)
    f0 = np.asarray(start_structure.frac_coords, dtype=float)
    f1 = np.asarray(end_structure.frac_coords, dtype=float)
    df = f1 - f0
    df -= np.round(df)
    f = f0 + alpha * df
    f -= np.floor(f)
    return Structure(
        lattice=start_structure.lattice,
        species=start_structure.species,
        coords=f,
        coords_are_cartesian=False,
        site_properties=start_structure.site_properties,
    )


def recover_valid_relaxation(original, optimized, mobile_indices):
    """Tenta aproveitar parcialmente uma relaxação inválida por backtracking."""
    if not has_bad_distances(optimized, mobile_indices=mobile_indices, verbose=False):
        return optimized.copy(), 1.0, "accepted"

    policy = str(INVALID_RELAXATION_POLICY).lower()
    if policy == "error":
        return None, None, "error"

    if policy == "backtrack":
        for alpha in RELAX_BACKTRACK_FACTORS:
            trial = interpolate_structures_pbc(original, optimized, alpha)
            if not has_bad_distances(trial, mobile_indices=mobile_indices, verbose=False):
                return trial, float(alpha), "backtracked"

    # revert, ou fallback final do backtrack
    return original.copy(), 0.0, "reverted"


def relax_path_locally(path, model, mobile_indices, relax_endpoints=False, label="final"):
    """
    Relaxa localmente as imagens. Uma geometria inválida não derruba o cálculo:
    ela é recuperada por backtracking ou revertida, conforme configuração.
    """
    relaxed = []
    energies = []
    metadata = []

    for i, structure in enumerate(path):
        original = structure.copy()
        is_endpoint = (i == 0 or i == len(path) - 1)
        relax_status = "not_relaxed"
        relax_alpha = np.nan

        if is_endpoint and not relax_endpoints:
            s = original.copy()
            neigh = []
            mobopt = []
            did_relax = False
        else:
            print(f"  Relaxação local {label}: imagem {i + 1}/{len(path)}")
            optimized, neigh, mobopt = optimize_local_region_around_mobile_atoms(
                structure=original,
                model=model,
                mobile_indices=mobile_indices,
                radius_opt=RADIUS_OPT,
                opt_mode=OPT_MODE,
                fmax=OPT_FMAX,
                steps=OPT_STEPS,
                logfile=OPT_LOGFILE,
            )
            did_relax = True

            if has_bad_distances(optimized, mobile_indices=mobile_indices, verbose=True):
                s, relax_alpha, relax_status = recover_valid_relaxation(
                    original, optimized, mobile_indices
                )
                if s is None:
                    raise RuntimeError(
                        f"Relaxação local produziu distância inválida na imagem {i}."
                    )
                print(
                    f"    AVISO: relaxação inválida na imagem {i + 1}; "
                    f"policy={INVALID_RELAXATION_POLICY}, status={relax_status}, "
                    f"alpha={relax_alpha:.4f}"
                )
            else:
                s = optimized
                relax_alpha = 1.0
                relax_status = "accepted"

        e_total, e_per_atom = chgnet_energy(model, s)
        relaxed.append(s)
        energies.append(e_total)
        metadata.append({
            "opt_neig": did_relax,
            "opt_mode": OPT_MODE if did_relax else "none",
            "radius_opt_A": float(RADIUS_OPT) if did_relax else np.nan,
            "n_optimized_neighbors": len(neigh),
            "optimized_neighbor_indices": " ".join(str(x) for x in neigh),
            "n_optimized_mobile_atoms": len(mobopt),
            "optimized_mobile_indices": " ".join(str(x) for x in mobopt),
            "relax_status": relax_status,
            "relax_alpha": relax_alpha,
            "energy_total_CHGNet_eV": e_total,
            "energy_per_atom_CHGNet_eV": e_per_atom,
        })

    return relaxed, energies, metadata


def run_final_ci_neb(path, model, mobile_indices, output_dir):
    """CI-NEB verdadeiro do ASE, usando o caminho estocástico como chute inicial."""
    try:
        from ase.mep import NEB
    except ImportError:
        from ase.neb import NEB

    images = [AseAtomsAdaptor.get_atoms(s) for s in path]

    optimizable = set(int(i) for i in mobile_indices)
    if FINAL_NEB_RELAX_NEIGHBORS:
        for s in path:
            optimizable.update(
                get_neighbor_indices_for_local_optimization(
                    s, mobile_indices, RADIUS_OPT
                )
            )

    fixed = [i for i in range(len(path[0])) if i not in optimizable]

    for atoms in images:
        atoms.calc = CHGNetCalculator(model=model)
        atoms.set_constraint(FixAtoms(indices=fixed))

    neb = NEB(images, k=float(FINAL_NEB_K), climb=bool(FINAL_NEB_CLIMB))
    logfile = os.path.join(output_dir, FINAL_NEB_LOGFILE)
    dyn = FIRE(neb, logfile=logfile)
    dyn.run(fmax=float(FINAL_NEB_FMAX), steps=int(FINAL_NEB_STEPS))

    final_structures = [AseAtomsAdaptor.get_structure(atoms) for atoms in images]
    rows = []

    for i, s in enumerate(final_structures):
        e_total, e_per_atom = chgnet_energy(model, s)
        rows.append({
            "lambda_index": i,
            "energy_total_CHGNet_eV": e_total,
            "energy_per_atom_CHGNet_eV": e_per_atom,
        })

    e0 = rows[0]["energy_total_CHGNet_eV"]
    for row in rows:
        row["delta_E_CHGNet_eV"] = row["energy_total_CHGNet_eV"] - e0

    xyz_path = os.path.join(output_dir, FINAL_NEB_XYZ)
    write(xyz_path, [AseAtomsAdaptor.get_atoms(s) for s in final_structures])
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, FINAL_NEB_CSV), index=False)

    return final_structures, rows


def get_neighbor_indices_for_local_optimization(structure, mobile_indices, radius_opt):
    """
    Seleciona os átomos fixos que ficam dentro de radius_opt Å
    de qualquer átomo móvel, usando distância periódica PBC.

    Os átomos móveis NÃO entram na lista de otimização: eles ficam fixos.
    """

    mobile_set = set(int(x) for x in mobile_indices)
    neighbor_set = set()

    for j in range(len(structure)):
        if j in mobile_set:
            continue

        for i in mobile_set:
            dist = float(structure.get_distance(i, j))
            if dist <= float(radius_opt):
                neighbor_set.add(j)
                break

    return sorted(neighbor_set)


def check_opt_mode():
    allowed = [
        "neighbors_only",
        "mobile_and_neighbors",
        "mobile_com_fixed_and_neighbors",
    ]

    if OPT_MODE not in allowed:
        raise ValueError(
            f"OPT_MODE precisa ser um destes: {allowed}. Valor atual: {OPT_MODE}"
        )


def recenter_mobile_group_to_initial_com(atoms, mobile_indices, target_com):
    """
    Reposiciona somente os átomos móveis para que o centro de massa do grupo
    volte ao valor target_com, preservando as posições relativas internas
    naquele passo.
    """

    mobile_indices = np.array(mobile_indices, dtype=int)
    positions = atoms.get_positions()
    masses = atoms.get_masses()[mobile_indices]

    current_com = np.average(
        positions[mobile_indices],
        axis=0,
        weights=masses,
    )

    shift = np.array(target_com, dtype=float) - current_com
    positions[mobile_indices] += shift
    atoms.set_positions(positions)


def optimize_local_region_around_mobile_atoms(
    structure,
    model,
    mobile_indices,
    radius_opt,
    opt_mode="neighbors_only",
    fmax=0.05,
    steps=200,
    logfile=None,
):
    """
    Otimiza localmente a região próxima dos átomos móveis.

    Modos:

      neighbors_only:
        - átomos móveis ficam fixos;
        - vizinhos dentro de radius_opt relaxam;
        - resto fica fixo.

      mobile_and_neighbors:
        - átomos móveis relaxam livremente;
        - vizinhos dentro de radius_opt relaxam;
        - resto fica fixo.

      mobile_com_fixed_and_neighbors:
        - átomos móveis relaxam internamente;
        - vizinhos dentro de radius_opt relaxam;
        - resto fica fixo;
        - após cada passo do otimizador, o centro de massa dos átomos móveis
          é recolocado no centro de massa original da estrutura sorteada.
    """

    allowed = [
        "neighbors_only",
        "mobile_and_neighbors",
        "mobile_com_fixed_and_neighbors",
    ]

    if opt_mode not in allowed:
        raise ValueError(
            f"opt_mode precisa ser um destes: {allowed}. Valor atual: {opt_mode}"
        )

    neighbor_indices = get_neighbor_indices_for_local_optimization(
        structure=structure,
        mobile_indices=mobile_indices,
        radius_opt=radius_opt,
    )

    mobile_set = set(int(x) for x in mobile_indices)
    neighbor_set = set(int(x) for x in neighbor_indices)

    if opt_mode == "neighbors_only":
        optimizable_set = neighbor_set
    else:
        optimizable_set = neighbor_set | mobile_set

    if len(optimizable_set) == 0:
        return structure.copy(), [], []

    fixed_indices = [
        i for i in range(len(structure))
        if i not in optimizable_set
    ]

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = CHGNetCalculator(model=model)
    atoms.set_constraint(FixAtoms(indices=fixed_indices))

    target_mobile_com = None
    if opt_mode == "mobile_com_fixed_and_neighbors":
        mobile_array = np.array(sorted(mobile_set), dtype=int)
        masses = atoms.get_masses()[mobile_array]
        target_mobile_com = np.average(
            atoms.get_positions()[mobile_array],
            axis=0,
            weights=masses,
        )

    dyn = FIRE(atoms, logfile=logfile)

    if opt_mode == "mobile_com_fixed_and_neighbors":
        # irun permite recentralizar o grupo móvel após cada passo.
        for _ in dyn.irun(fmax=float(fmax), steps=int(steps)):
            recenter_mobile_group_to_initial_com(
                atoms=atoms,
                mobile_indices=sorted(mobile_set),
                target_com=target_mobile_com,
            )
    else:
        dyn.run(fmax=float(fmax), steps=int(steps))

    optimized_structure = AseAtomsAdaptor.get_structure(atoms)
    opt_coords = optimized_structure.cart_coords.copy()
    original_coords = structure.cart_coords

    if opt_mode == "neighbors_only":
        # Garante que os átomos móveis permanecem exatamente na posição sorteada.
        for idx in mobile_set:
            opt_coords[idx] = original_coords[idx]

    elif opt_mode == "mobile_com_fixed_and_neighbors":
        # Garante mais uma vez o COM dos móveis, agora no objeto pymatgen final.
        mobile_array = np.array(sorted(mobile_set), dtype=int)
        masses = np.array([float(optimized_structure[i].specie.atomic_mass) for i in mobile_array])
        current_com = np.average(opt_coords[mobile_array], axis=0, weights=masses)
        target_com = np.average(original_coords[mobile_array], axis=0, weights=masses)
        opt_coords[mobile_array] += target_com - current_com

    optimized_structure = Structure(
        lattice=structure.lattice,
        species=structure.species,
        coords=opt_coords,
        coords_are_cartesian=True,
        site_properties=structure.site_properties,
    )

    optimized_mobile_indices = sorted(mobile_set) if opt_mode != "neighbors_only" else []

    return optimized_structure, neighbor_indices, optimized_mobile_indices


# Compatibilidade com nomes antigos no código/conversas anteriores.
def optimize_neighbors_around_mobile_atoms(
    structure,
    model,
    mobile_indices,
    radius_opt,
    fmax=0.05,
    steps=200,
    logfile=None,
):
    optimized_structure, neighbor_indices, _ = optimize_local_region_around_mobile_atoms(
        structure=structure,
        model=model,
        mobile_indices=mobile_indices,
        radius_opt=radius_opt,
        opt_mode="neighbors_only",
        fmax=fmax,
        steps=steps,
        logfile=logfile,
    )
    return optimized_structure, neighbor_indices


def chgnet_energy(model, structure):
    prediction = model.predict_structure(structure)

    e = float(np.array(prediction["e"]).reshape(-1)[0])

    if CHGNET_ENERGY_IS_PER_ATOM:
        energy_per_atom = e
        energy_total = e * len(structure)
    else:
        energy_total = e
        energy_per_atom = e / len(structure)

    return energy_total, energy_per_atom


def structure_to_ase_atoms(structure, info_dict=None):
    atoms = AseAtomsAdaptor.get_atoms(structure)

    if info_dict is not None:
        for key, value in info_dict.items():
            atoms.info[key] = value

    return atoms


# ============================================================
# Funções para DeltaG
# ============================================================

def clean_vibration_files(vib_name):
    patterns = [
        vib_name,
        vib_name + ".all.json",
        vib_name + ".*.json",
        vib_name + ".*.pckl",
    ]

    for pattern in patterns:
        for path in glob.glob(pattern):
            if os.path.isdir(path):
                shutil.rmtree(path)
            elif os.path.isfile(path):
                os.remove(path)


def filter_vibrational_energies(vib_energies):
    real_modes = []
    imaginary_modes = []
    soft_real_modes = []

    for e in vib_energies:
        e_complex = complex(e)

        if abs(e_complex.imag) > IMAG_TOL_EV:
            imaginary_modes.append(e_complex)
            continue

        e_real = float(e_complex.real)

        if e_real < MIN_REAL_MODE_EV:
            soft_real_modes.append(e_real)
            continue

        real_modes.append(e_real)

    return real_modes, imaginary_modes, soft_real_modes


def build_calculator_for_thermo(model, lambda_index, lam, output_dir):
    """
    Retorna uma calculadora ASE para o cálculo termoquímico.

    CODE_USED = CHGNET:
        usa CHGNetCalculator.

    CODE_USED = GPAW:
        usa GPAW/PW/DFT.
    """

    code = CODE_USED.upper()

    if code == "CHGNET":
        return CHGNetCalculator(model=model)

    if code == "GPAW":
        from gpaw import GPAW, PW, FermiDirac

        txt_file = os.path.join(
            output_dir,
            "gpaw_outputs",
            f"gpaw_lambda_{lambda_index:03d}_{lam:.4f}.txt"
        )

        kwargs = dict(
            mode=PW(GPAW_PW_CUTOFF),
            xc=GPAW_XC,
            kpts=GPAW_KPTS,
            occupations=FermiDirac(GPAW_SMEARING),
            convergence=GPAW_CONVERGENCE,
            txt=txt_file,
        )

        if GPAW_PARALLEL is not None:
            kwargs["parallel"] = GPAW_PARALLEL

        return GPAW(**kwargs)

    raise ValueError(f"CODE_USED inválido: {CODE_USED}")


def calculate_thermo_for_structure(
    structure,
    model,
    lambda_index,
    lam,
    thermo_indices,
    output_dir,
):
    """
    Calcula E, ZPE, G_vib e G_total para uma estrutura.

    A calculadora usada é definida por CODE_USED:
        CHGNET ou GPAW.
    """

    code = CODE_USED.upper()

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = build_calculator_for_thermo(
        model=model,
        lambda_index=lambda_index,
        lam=lam,
        output_dir=output_dir,
    )

    e_elec = atoms.get_potential_energy()

    if code == "GPAW" and GPAW_SAVE_GPW:
        gpw_file = os.path.join(
            output_dir,
            "gpaw_outputs",
            f"gpaw_lambda_{lambda_index:03d}_{lam:.4f}.gpw"
        )
        atoms.calc.write(gpw_file, mode="all")

    vib_name = os.path.join(
        output_dir,
        "vibrations",
        f"vib_{code.lower()}_lambda_{lambda_index:03d}_{lam:.4f}"
    )

    # Importante: o ASE Vibrations reutiliza arquivos de cache.
    # Se uma execução anterior parou no meio, podem sobrar arquivos .json/.pckl
    # incompletos e causar erro do tipo:
    # TypeError: 'NoneType' object is not subscriptable
    # Por segurança, esta versão limpa o cache antes de cada cálculo vibracional.
    if OVERWRITE_VIBRATIONS:
        clean_vibration_files(vib_name)

    vib = Vibrations(
        atoms,
        indices=thermo_indices,
        name=vib_name,
    )

    try:
        vib.run()
        vib_energies = vib.get_energies()
    except Exception as exc:
        print(
            f"  Falha ao ler/calcular vibrações em lambda={lam:.4f}. "
            "Limpando cache de vibração e tentando novamente..."
        )
        clean_vibration_files(vib_name)

        vib = Vibrations(
            atoms,
            indices=thermo_indices,
            name=vib_name,
        )
        vib.run()
        vib_energies = vib.get_energies()

    real_modes, imaginary_modes, soft_real_modes = filter_vibrational_energies(
        vib_energies
    )

    if len(real_modes) == 0:
        raise RuntimeError(
            f"Nenhum modo vibracional real restou em lambda={lam:.4f}. "
            "Verifique THERMO_INDICES ou a geometria."
        )

    thermo = HarmonicThermo(vib_energies=real_modes)

    zpe = thermo.get_ZPE_correction()
    g_vib = thermo.get_helmholtz_energy(temperature=TEMPERATURE_K)

    g_total = e_elec + g_vib

    summary_path = os.path.join(
        output_dir,
        "thermo_summaries",
        f"summary_{code.lower()}_lambda_{lambda_index:03d}_{lam:.4f}.txt"
    )

    with open(summary_path, "w") as f:
        f.write(f"code_used: {code}\n")
        f.write(f"lambda_index: {lambda_index}\n")
        f.write(f"lambda: {lam:.8f}\n")
        f.write(f"thermo_indices: {thermo_indices}\n")
        f.write(f"E_{code}_eV: {e_elec:.12f}\n")
        f.write(f"ZPE_{code}_eV: {zpe:.12f}\n")
        f.write(f"G_vib_{code}_eV: {g_vib:.12f}\n")
        f.write(f"G_total_{code}_eV: {g_total:.12f}\n")
        f.write(f"n_real_modes_used: {len(real_modes)}\n")
        f.write(f"n_imaginary_modes_removed: {len(imaginary_modes)}\n")
        f.write(f"n_soft_real_modes_removed: {len(soft_real_modes)}\n")

        if code == "GPAW":
            f.write("\nGPAW parameters:\n")
            f.write(f"xc: {GPAW_XC}\n")
            f.write(f"pw_cutoff_eV: {GPAW_PW_CUTOFF}\n")
            f.write(f"kpts: {GPAW_KPTS}\n")
            f.write(f"smearing_eV: {GPAW_SMEARING}\n")
            f.write(f"convergence: {GPAW_CONVERGENCE}\n")

        f.write("\nReal modes used, eV:\n")
        for x in real_modes:
            f.write(f"{x:.12f}\n")

        f.write("\nImaginary modes removed, eV:\n")
        for x in imaginary_modes:
            f.write(f"{x}\n")

        f.write("\nSoft real modes removed, eV:\n")
        for x in soft_real_modes:
            f.write(f"{x:.12f}\n")

    result = {
        f"E_{code}_eV": e_elec,
        f"ZPE_{code}_eV": zpe,
        f"G_vib_{code}_eV": g_vib,
        f"G_total_{code}_eV": g_total,
        "n_real_modes_used": len(real_modes),
        "n_imaginary_modes_removed": len(imaginary_modes),
        "n_soft_real_modes_removed": len(soft_real_modes),
    }

    return result


# ============================================================
# Programa principal
# ============================================================


def main():
    check_code_used()
    check_constraint_type()
    check_opt_mode()

    code = CODE_USED.upper()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if SAVE_BEST_CIFS:
        os.makedirs(os.path.join(OUTPUT_DIR, "best_cifs"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "iteration_cifs"), exist_ok=True)

    if CALCULATE_THERMO:
        os.makedirs(os.path.join(OUTPUT_DIR, "vibrations"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "thermo_summaries"), exist_ok=True)
        if code == "GPAW":
            os.makedirs(os.path.join(OUTPUT_DIR, "gpaw_outputs"), exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    initial = Structure.from_file(INITIAL_CIF)
    final = Structure.from_file(FINAL_CIF)

    ind_ini_list, ind_fin_list, base_displacements = (
        prepare_mobile_indices_and_displacements(IND_INI, IND_FIN)
    )
    check_indices(initial, final, ind_ini_list, ind_fin_list)

    print("Sistema carregado.")
    print(f"  Átomos initial: {len(initial)}")
    print(f"  Átomos final: {len(final)}")
    print(f"  Átomos móveis: {ind_ini_list}")
    print(f"  N_LAMBDA = {N_LAMBDA}")
    print(f"  N_RANDOM_PER_LAMBDA = {N_RANDOM_PER_LAMBDA}")
    print_distance_filter_settings()

    print("\nNovo método:")
    print("  busca estocástica iterativa + k-medoids + seleção global contínua")
    print(f"  clusters/lambda = {N_CLUSTERS_PER_LAMBDA}")
    print(f"  representantes/cluster = {REPRESENTATIVES_PER_CLUSTER}")
    print(f"  anneal decay = {ANNEAL_DECAY}")
    print(f"  tolerância ΔR = {CONVERGENCE_RMSD_A:.6f} Å")
    print(f"  tolerância ΔE = {CONVERGENCE_ENERGY_EV:.6f} eV")
    print(f"  continuidade = {PATH_CONTINUITY_WEIGHT_EV_PER_A2:.6f} eV/Å²")
    print(f"  relaxar em cada iteração = {RELAX_SELECTED_EACH_ITERATION}")
    print(f"  CI-NEB final = {RUN_FINAL_CI_NEB}")
    print(f"  adaptive sampling = {ADAPTIVE_SAMPLING}")
    print(f"  invalid relaxation policy = {INVALID_RELAXATION_POLICY}")

    print("\nCarregando CHGNet...")
    model = CHGNet.load()
    if DEVICE is not None:
        model.to(DEVICE)

    lambdas, reference_path = make_reference_path(
        initial, final, ind_ini_list, ind_fin_list, N_LAMBDA
    )

    reference_energies = []
    for i, s in enumerate(reference_path):
        if has_bad_distances(s, mobile_indices=ind_ini_list, verbose=False):
            print(f"AVISO: imagem linear inicial {i} viola filtro de distância.")
        e_total, _ = chgnet_energy(model, s)
        reference_energies.append(e_total)

    all_trial_rows = []
    cluster_rep_rows = []
    iteration_rows = []
    iteration_xyz_atoms = []

    stable_count = 0
    stop_reason = "max_outer_iterations"
    final_selected_metadata = None

    for outer in range(int(MAX_OUTER_ITERATIONS)):
        raw_noise_scale = float(ANNEAL_DECAY) ** outer
        noise_scale = max(float(ANNEAL_MIN_SCALE), raw_noise_scale)

        print("\n" + "=" * 70)
        print(f"ITERAÇÃO EXTERNA {outer + 1}/{MAX_OUTER_ITERATIONS}")
        print(f"noise_scale = {noise_scale:.8f}")
        print("=" * 70)

        representatives_by_lambda = []
        all_candidates_by_lambda = []

        for ilam, (lam, ref_structure) in enumerate(zip(lambdas, reference_path)):
            print(f"  lambda {ilam + 1:02d}/{len(lambdas)} = {lam:.4f}")

            candidates = []
            n_reject_distance = 0
            n_reject_chgnet = 0

            endpoint = (ilam == 0 or ilam == len(lambdas) - 1)

            if INCLUDE_REFERENCE_AS_CANDIDATE or (endpoint and not PERTURB_ENDPOINTS):
                if has_bad_distances(ref_structure, mobile_indices=ind_ini_list, verbose=False):
                    print("    AVISO: referência viola o filtro atual e não será candidata.")
                else:
                    try:
                        e_total, e_per_atom = chgnet_energy(model, ref_structure)
                        candidates.append({
                            "candidate_id": f"iter{outer:03d}_lam{ilam:03d}_ref",
                            "outer_iteration": outer,
                            "lambda": float(lam),
                            "lambda_index": ilam,
                            "trial": -1,
                            "structure": ref_structure.copy(),
                            "energy_total_CHGNet_eV": e_total,
                            "energy_per_atom_CHGNet_eV": e_per_atom,
                            "descriptor": structural_descriptor(
                                ref_structure,
                                ind_ini_list,
                                DESCRIPTOR_NEAREST_FIXED,
                            ),
                            "is_reference": True,
                        })
                    except Exception as exc:
                        print(f"    Falha CHGNet na referência: {exc}")

            n_random = int(N_RANDOM_PER_LAMBDA)
            if endpoint and not PERTURB_ENDPOINTS:
                n_random = 0

            accepted_random = 0
            trial_counter = 0
            local_noise_scale = float(noise_scale)
            n_rounds = 1 + (int(ADAPTIVE_MAX_RETRIES) if ADAPTIVE_SAMPLING else 0)

            for retry in range(n_rounds):
                if n_random == 0:
                    break

                # Primeira rodada usa N_RANDOM_PER_LAMBDA. Retentativas só ocorrem
                # quando a aceitação aleatória ficou muito baixa.
                if retry > 0:
                    if accepted_random >= int(ADAPTIVE_MIN_RANDOM_ACCEPTED):
                        break
                    local_noise_scale *= float(ADAPTIVE_NOISE_SHRINK)
                    print(
                        f"    baixa aceitação; retry {retry}/{ADAPTIVE_MAX_RETRIES} "
                        f"com noise_scale_local={local_noise_scale:.8f}"
                    )

                for _ in range(n_random):
                    itrial = trial_counter
                    trial_counter += 1
                    trial = make_trial_around_reference(
                        reference=ref_structure,
                        mobile_indices=ind_ini_list,
                        base_displacements=base_displacements,
                        noise_scale=local_noise_scale,
                        rng=rng,
                        perturb=True,
                    )

                    if has_bad_distances(trial, mobile_indices=ind_ini_list, verbose=False):
                        n_reject_distance += 1
                        continue

                    try:
                        e_total, e_per_atom = chgnet_energy(model, trial)
                    except Exception as exc:
                        n_reject_chgnet += 1
                        print(
                            f"    Falha CHGNet em lambda={lam:.4f}, trial={itrial}: {exc}"
                        )
                        continue

                    accepted_random += 1
                    candidates.append({
                        "candidate_id": f"iter{outer:03d}_lam{ilam:03d}_trial{itrial:05d}",
                        "outer_iteration": outer,
                        "lambda": float(lam),
                        "lambda_index": ilam,
                        "trial": itrial,
                        "structure": trial,
                        "energy_total_CHGNet_eV": e_total,
                        "energy_per_atom_CHGNet_eV": e_per_atom,
                        "descriptor": structural_descriptor(
                            trial,
                            ind_ini_list,
                            DESCRIPTOR_NEAREST_FIXED,
                        ),
                        "is_reference": False,
                        "local_noise_scale": local_noise_scale,
                    })

            if len(candidates) == 0:
                raise RuntimeError(
                    f"Nenhuma estrutura aceita em lambda={lam:.4f}, iteração={outer}. "
                    "Ajuste deslocamentos ou filtros de distância."
                )

            reps = cluster_candidates(candidates, N_CLUSTERS_PER_LAMBDA)
            representatives_by_lambda.append(reps)
            all_candidates_by_lambda.append(candidates)

            print(
                f"    aceitas={len(candidates)}, reps={len(reps)}, "
                f"rej_dist={n_reject_distance}, rej_CHGNet={n_reject_chgnet}, "
                f"random_aceitas={accepted_random}, noise_local={local_noise_scale:.6g}"
            )

        selected, path_objective = select_continuous_path(
            representatives_by_lambda,
            ind_ini_list,
        )
        selected_ids = {c["candidate_id"] for c in selected}

        # Agora que sabemos o caminho global, salvamos todos os trials com seus clusters.
        for candidates in all_candidates_by_lambda:
            for c in candidates:
                row = {
                    "candidate_id": c["candidate_id"],
                    "outer_iteration": c["outer_iteration"],
                    "lambda": c["lambda"],
                    "lambda_index": c["lambda_index"],
                    "trial": c["trial"],
                    "energy_total_CHGNet_eV": c["energy_total_CHGNet_eV"],
                    "energy_per_atom_CHGNet_eV": c["energy_per_atom_CHGNet_eV"],
                    "cluster_id": c.get("cluster_id", -1),
                    "is_reference": bool(c.get("is_reference", False)),
                    "is_cluster_representative": bool(c.get("is_cluster_representative", False)),
                    "representative_type": c.get("representative_type", ""),
                    "selected_in_path": c["candidate_id"] in selected_ids,
                    "noise_scale": noise_scale,
                    "local_noise_scale": c.get("local_noise_scale", noise_scale),
                }
                all_trial_rows.append(row)

                if row["is_cluster_representative"]:
                    cluster_rep_rows.append(row.copy())

        selected_path = [c["structure"].copy() for c in selected]
        selected_energies = [float(c["energy_total_CHGNet_eV"]) for c in selected]

        if RELAX_SELECTED_EACH_ITERATION and OPT_NEIG:
            selected_path, selected_energies, relax_meta = relax_path_locally(
                selected_path,
                model,
                ind_ini_list,
                relax_endpoints=RELAX_ENDPOINTS,
                label=f"iter {outer}",
            )
            for c, meta in zip(selected, relax_meta):
                c.update(meta)
        else:
            relax_meta = [
                {
                    "opt_neig": False,
                    "opt_mode": "none",
                    "radius_opt_A": np.nan,
                    "n_optimized_neighbors": 0,
                    "optimized_neighbor_indices": "",
                    "n_optimized_mobile_atoms": 0,
                    "optimized_mobile_indices": "",
                    "relax_status": "not_relaxed",
                    "relax_alpha": np.nan,
                }
                for _ in selected
            ]

        delta_r, delta_e = compute_path_delta(
            reference_path,
            selected_path,
            reference_energies,
            selected_energies,
            ind_ini_list,
        )

        converged_now = (
            outer + 1 >= int(MIN_OUTER_ITERATIONS)
            and np.isfinite(delta_r)
            and np.isfinite(delta_e)
            and delta_r < float(CONVERGENCE_RMSD_A)
            and delta_e < float(CONVERGENCE_ENERGY_EV)
            and noise_scale <= float(CONVERGENCE_MAX_NOISE_SCALE)
        )

        if converged_now:
            stable_count += 1
        else:
            stable_count = 0

        max_energy = max(selected_energies)
        min_energy = min(selected_energies)
        barrier_est = max_energy - selected_energies[0]

        iteration_rows.append({
            "outer_iteration": outer,
            "noise_scale": noise_scale,
            "path_objective": path_objective,
            "delta_R_max_A": delta_r,
            "delta_E_max_eV": delta_e,
            "path_energy_min_eV": min_energy,
            "path_energy_max_eV": max_energy,
            "barrier_estimate_CHGNet_eV": barrier_est,
            "converged_this_iteration": converged_now,
            "consecutive_converged": stable_count,
        })

        print(f"  objetivo global do caminho = {path_objective:.8f}")
        print(f"  ΔR_max = {delta_r:.8f} Å")
        print(f"  ΔE_max = {delta_e:.8f} eV")
        print(f"  barreira CHGNet estimada = {barrier_est:.8f} eV")
        print(f"  ciclos convergidos consecutivos = {stable_count}")

        # Salva a string dessa iteração para visualização posterior.
        for ilam, (lam, s, e) in enumerate(zip(lambdas, selected_path, selected_energies)):
            atoms = structure_to_ase_atoms(s, info_dict={
                "outer_iteration": outer,
                "lambda": float(lam),
                "lambda_index": ilam,
                "energy_total_CHGNet_eV": float(e),
                "noise_scale": float(noise_scale),
            })
            iteration_xyz_atoms.append(atoms)

            s.to(
                filename=os.path.join(
                    OUTPUT_DIR,
                    "iteration_cifs",
                    f"iter_{outer:03d}_lambda_{ilam:03d}_{lam:.4f}.cif",
                )
            )

        reference_path = [s.copy() for s in selected_path]
        reference_energies = list(selected_energies)
        final_selected_metadata = [dict(c) for c in selected]

        if stable_count >= int(CONSECUTIVE_CONVERGED_ITERATIONS):
            stop_reason = "converged"
            print("\nConvergência do caminho atingida.")
            break

    # Salva histórico bruto antes das etapas finais caras.
    pd.DataFrame(all_trial_rows).to_csv(
        os.path.join(OUTPUT_DIR, ALL_RESULTS_CSV), index=False
    )
    pd.DataFrame(cluster_rep_rows).to_csv(
        os.path.join(OUTPUT_DIR, CLUSTER_REPRESENTATIVES_CSV), index=False
    )
    pd.DataFrame(iteration_rows).to_csv(
        os.path.join(OUTPUT_DIR, ITERATION_HISTORY_CSV), index=False
    )
    write(os.path.join(OUTPUT_DIR, ITERATION_PATH_XYZ), iteration_xyz_atoms)

    final_path = [s.copy() for s in reference_path]
    final_energies = list(reference_energies)

    # Relaxação local final, preservando a lógica do neb6.py original.
    final_relax_meta = [
        {
            "opt_neig": False,
            "opt_mode": "none",
            "radius_opt_A": np.nan,
            "n_optimized_neighbors": 0,
            "optimized_neighbor_indices": "",
            "n_optimized_mobile_atoms": 0,
            "optimized_mobile_indices": "",
            "relax_status": "not_relaxed",
            "relax_alpha": np.nan,
        }
        for _ in final_path
    ]

    if OPT_NEIG and not RELAX_SELECTED_EACH_ITERATION:
        print("\nAplicando relaxação local final ao caminho selecionado...")
        final_path, final_energies, final_relax_meta = relax_path_locally(
            final_path,
            model,
            ind_ini_list,
            relax_endpoints=RELAX_ENDPOINTS,
            label="final",
        )

    final_stage = "clustered_stochastic_path"

    if RUN_FINAL_CI_NEB:
        print("\nExecutando CI-NEB verdadeiro com CHGNet...")
        final_path, neb_rows = run_final_ci_neb(
            final_path,
            model,
            ind_ini_list,
            OUTPUT_DIR,
        )
        final_energies = [r["energy_total_CHGNet_eV"] for r in neb_rows]
        final_stage = "ci_neb_chgnet"

    # ========================================================
    # Termoquímica APENAS no caminho final
    # ========================================================
    best_rows = []

    for ilam, (lam, structure, energy_total) in enumerate(
        zip(lambdas, final_path, final_energies)
    ):
        energy_total, energy_per_atom = chgnet_energy(model, structure)

        selected_meta = final_selected_metadata[ilam] if final_selected_metadata else {}
        relax_meta = final_relax_meta[ilam]

        row = {
            "lambda": float(lam),
            "lambda_index": ilam,
            "outer_iteration_selected": selected_meta.get("outer_iteration", np.nan),
            "trial": selected_meta.get("trial", np.nan),
            "cluster_id": selected_meta.get("cluster_id", np.nan),
            "representative_type": selected_meta.get("representative_type", ""),
            "energy_total_CHGNet_eV": energy_total,
            "energy_per_atom_CHGNet_eV": energy_per_atom,
            "opt_neig": relax_meta.get("opt_neig", False),
            "opt_mode": relax_meta.get("opt_mode", "none"),
            "radius_opt_A": relax_meta.get("radius_opt_A", np.nan),
            "n_optimized_neighbors": relax_meta.get("n_optimized_neighbors", 0),
            "optimized_neighbor_indices": relax_meta.get("optimized_neighbor_indices", ""),
            "n_optimized_mobile_atoms": relax_meta.get("n_optimized_mobile_atoms", 0),
            "optimized_mobile_indices": relax_meta.get("optimized_mobile_indices", ""),
            "relax_status": relax_meta.get("relax_status", "not_relaxed"),
            "relax_alpha": relax_meta.get("relax_alpha", np.nan),
            "final_stage": final_stage,
            "stop_reason": stop_reason,
        }

        if CALCULATE_THERMO:
            print(f"\nTermoquímica final: lambda={lam:.4f} com {code}")
            thermo_result = calculate_thermo_for_structure(
                structure=structure,
                model=model,
                lambda_index=ilam,
                lam=lam,
                thermo_indices=THERMO_INDICES,
                output_dir=OUTPUT_DIR,
            )
            row.update(thermo_result)

        best_rows.append(row)

    best_df = pd.DataFrame(best_rows)

    e0_chgnet = best_df.iloc[0]["energy_total_CHGNet_eV"]
    e0_per_atom = best_df.iloc[0]["energy_per_atom_CHGNet_eV"]
    best_df["delta_E_CHGNet_eV"] = best_df["energy_total_CHGNet_eV"] - e0_chgnet
    best_df["delta_E_per_atom_CHGNet_eV"] = best_df["energy_per_atom_CHGNet_eV"] - e0_per_atom

    # Compatibilidade com nomes antigos.
    best_df["energy_total_eV"] = best_df["energy_total_CHGNet_eV"]
    best_df["energy_per_atom_eV"] = best_df["energy_per_atom_CHGNet_eV"]
    best_df["delta_E_eV"] = best_df["delta_E_CHGNet_eV"]
    best_df["delta_E_eV_per_atom"] = best_df["delta_E_per_atom_CHGNet_eV"]

    if CALCULATE_THERMO:
        g_col = f"G_total_{code}_eV"
        e_col = f"E_{code}_eV"
        g0 = best_df.iloc[0][g_col]
        e0_used = best_df.iloc[0][e_col]
        best_df[f"delta_E_{code}_eV"] = best_df[e_col] - e0_used
        best_df[f"delta_G_{code}_eV"] = best_df[g_col] - g0
        best_df[f"G_minus_E_{code}_eV"] = best_df[g_col] - best_df[e_col]
        best_df["delta_G_eV"] = best_df[f"delta_G_{code}_eV"]
        best_df["G_total_eV"] = best_df[g_col]
        best_df["E_thermo_code_eV"] = best_df[e_col]

    best_path = os.path.join(OUTPUT_DIR, BEST_RESULTS_CSV)
    best_df.to_csv(best_path, index=False)

    # Salva estruturas finais.
    final_atoms = []
    for i, (s, row) in enumerate(zip(final_path, best_rows)):
        lam = float(lambdas[i])
        if SAVE_BEST_CIFS:
            s.to(
                filename=os.path.join(
                    OUTPUT_DIR,
                    "best_cifs",
                    f"best_lambda_{i:03d}_{lam:.4f}.cif",
                )
            )

        info = {
            "lambda": lam,
            "lambda_index": i,
            "energy_total_CHGNet_eV": float(best_df.iloc[i]["energy_total_CHGNet_eV"]),
            "delta_E_CHGNet_eV": float(best_df.iloc[i]["delta_E_CHGNet_eV"]),
            "cluster_id": int(best_df.iloc[i]["cluster_id"]) if np.isfinite(best_df.iloc[i]["cluster_id"]) else -1,
            "final_stage": final_stage,
            "stop_reason": stop_reason,
        }
        if CALCULATE_THERMO:
            info[f"G_total_{code}_eV"] = float(best_df.iloc[i][f"G_total_{code}_eV"])
            info[f"delta_G_{code}_eV"] = float(best_df.iloc[i][f"delta_G_{code}_eV"])

        final_atoms.append(structure_to_ase_atoms(s, info_dict=info))

    concatenated_path = os.path.join(OUTPUT_DIR, BEST_CONCATENATED_XYZ)
    write(concatenated_path, final_atoms)

    # ========================================================
    # Barreiras e plot
    # ========================================================
    barrier_deltaE = float(best_df["delta_E_CHGNet_eV"].max())
    idx_barrier = int(best_df["delta_E_CHGNet_eV"].idxmax())
    lambda_barrier = float(best_df.loc[idx_barrier, "lambda"])
    deltaE_rxn = float(best_df.iloc[-1]["delta_E_CHGNet_eV"])

    print("\n" + "=" * 70)
    print("FINALIZADO")
    print("=" * 70)
    print(f"Motivo da parada estocástica: {stop_reason}")
    print(f"Caminho final: {final_stage}")
    print(f"CSV de todos os trials: {os.path.join(OUTPUT_DIR, ALL_RESULTS_CSV)}")
    print(f"CSV dos representantes: {os.path.join(OUTPUT_DIR, CLUSTER_REPRESENTATIVES_CSV)}")
    print(f"Histórico de convergência: {os.path.join(OUTPUT_DIR, ITERATION_HISTORY_CSV)}")
    print(f"Caminho final CSV: {best_path}")
    print(f"Caminho final XYZ: {concatenated_path}")
    print(f"Barreira aproximada ΔE_CHGNet = {barrier_deltaE:.6f} eV")
    print(f"Lambda da barreira = {lambda_barrier:.4f}")
    print(f"ΔE de reação CHGNet = {deltaE_rxn:.6f} eV")

    if CALCULATE_THERMO:
        barrier_deltaG = float(best_df[f"delta_G_{code}_eV"].max())
        idx_g = int(best_df[f"delta_G_{code}_eV"].idxmax())
        lambda_g = float(best_df.loc[idx_g, "lambda"])
        deltaG_rxn = float(best_df.iloc[-1][f"delta_G_{code}_eV"])
        print(f"Barreira ΔG_{code} = {barrier_deltaG:.6f} eV")
        print(f"Lambda da barreira ΔG = {lambda_g:.4f}")
        print(f"ΔG de reação {code} = {deltaG_rxn:.6f} eV")

    plt.figure(figsize=(7, 5))
    plt.plot(
        best_df["lambda"],
        best_df["delta_E_CHGNet_eV"],
        marker="o",
        label="DeltaE, stochastic clustered path",
    )

    if CALCULATE_THERMO:
        plt.plot(
            best_df["lambda"],
            best_df[f"delta_G_{code}_eV"],
            marker="s",
            linestyle="--",
            label=f"DeltaG, {code} + harmonic vib.",
        )
        if code == "GPAW":
            plt.plot(
                best_df["lambda"],
                best_df[f"delta_E_{code}_eV"],
                marker="^",
                linestyle=":",
                label="DeltaE, GPAW single-point",
            )

    plt.xlabel("Coordenada de reação aproximada lambda")
    plt.ylabel("Energia relativa / energia livre relativa (eV)")
    plt.title("Caminho estocástico com clustering e continuidade")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join(OUTPUT_DIR, PLOT_FILE)
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Figura: {plot_path}")


if __name__ == "__main__":
    main()
