#!/usr/bin/env python3
"""Unmodified original k-medoids, structural descriptor, DP and utilities.
Extracted from cases/H/stochastic_source.py; SHA256 c09db6b04d2b57055fa220363f6be6cd1443b4d88269dc87bc607ba384c906e8.
Only heavyweight unused imports have been removed (numpy remains).
"""
import numpy as np
N_CLUSTERS_PER_LAMBDA=4
KMEDOIDS_MAX_ITER=100
REPRESENTATIVES_PER_CLUSTER=2
DESCRIPTOR_NEAREST_FIXED=6
PATH_ENERGY_WEIGHT=1.0
PATH_CONTINUITY_WEIGHT_EV_PER_A2=2.0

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
