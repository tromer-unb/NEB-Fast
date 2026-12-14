#!/usr/bin/env python3
"""Visualizador offline de índices 0-based e 1-based em initial/final CIF, com mapas e tabela completa."""
from __future__ import annotations
import argparse
import base64
import csv
import html
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parent
DEFAULT_HIGHLIGHT = {"H": [0], "Li": [0], "CO2": [152, 441, 442]}


def parse_indices(value):
    if value is None:
        return None
    return sorted(set(int(x.strip()) for x in value.split(",") if x.strip()))


def render(s, highlight, radius, out_png, caption, show_all=False):
    idx = set(highlight)
    if show_all:
        idx.update(range(len(s)))
    else:
        for m in highlight:
            idx.update(i for i in range(len(s)) if float(s.get_distance(m, i)) <= radius)
    order = sorted(idx)
    coords = np.array(s.cart_coords, dtype=float)
    chosen = coords[order]
    focus = coords[highlight]
    fig, axs = plt.subplots(1, 2, figsize=(17, 8), dpi=130)
    fig.suptitle(caption + " | índice Python (zero-based) / espécie", fontsize=14)
    for ax, xs, ys, names in (
        (axs[0], 0, 1, ("x", "y")),
        (axs[1], 0, 2, ("x", "z")),
    ):
        ax.scatter(coords[:, xs], coords[:, ys], c="#a0a0a0", s=10, alpha=0.22, zorder=1)
        ax.scatter(chosen[:, xs], chosen[:, ys], c="#1883b0", s=30, alpha=0.87, zorder=2)
        ax.scatter(focus[:, xs], focus[:, ys], c="#dd3d39", s=85, zorder=3)
        for i in order:
            ax.annotate(f"{i}:{s[i].specie}", (coords[i, xs], coords[i, ys]),
                        xytext=(3, 4), textcoords="offset points", fontsize=7,
                        color="#8d160e" if i in highlight else "#123a4a", zorder=4)
        lo = np.min(chosen[:, [xs, ys]], axis=0)
        hi = np.max(chosen[:, [xs, ys]], axis=0)
        span = np.maximum(hi - lo, 2.5)
        pad = 0.12 * span + 0.4
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(names[0] + " (Å)")
        ax.set_ylabel(names[1] + " (Å)")
        ax.grid(alpha=0.16)
    fig.text(0.02, 0.02, "Vermelho: átomo(s) móvel(is). Azul: vizinhança destacada. Cinza: rede total. O índice 1-based = índice Python + 1.",
             fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out_png)
    plt.close(fig)
    return order


def main():
    parser = argparse.ArgumentParser(description="Visualização estática offline e tabela de índices dos átomos")
    parser.add_argument("--case", choices=DEFAULT_HIGHLIGHT.keys())
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--final", type=Path)
    parser.add_argument("--highlight", help="Índices zero-based separados por vírgulas, ex.: 152,441,442")
    parser.add_argument("--radius", type=float, default=4.5, help="raio (Å) da região anotada")
    parser.add_argument("--all-labels", action="store_true", help="rotula todos (pode ficar ilegível para 443 átomos)")
    parser.add_argument("--out", type=Path, help="diretório de saída")
    args = parser.parse_args()
    if args.case:
        case_dir = ROOT / "cases" / args.case
        initial = args.initial or (case_dir / "initial.cif")
        final = args.final or (case_dir / "final.cif")
        out = args.out or (case_dir / "indices")
        highlight = parse_indices(args.highlight) or DEFAULT_HIGHLIGHT[args.case]
    else:
        if not (args.initial and args.final):
            parser.error("informe --case OU ambos --initial e --final")
        initial, final = args.initial, args.final
        out = args.out or Path("indices")
        highlight = parse_indices(args.highlight) or [0]
    a, b = Structure.from_file(initial), Structure.from_file(final)
    if len(a) != len(b):
        raise ValueError("CIFs com número de átomos diferente")
    if [str(x.specie) for x in a] != [str(x.specie) for x in b]:
        raise ValueError("Ordem ou espécie atômica diferente")
    if not all(0 <= i < len(a) for i in highlight):
        raise ValueError("Índice fora da estrutura")
    out.mkdir(parents=True, exist_ok=True)
    ia, ib = out / "initial_indices.png", out / "final_indices.png"
    near_a = render(a, highlight, args.radius, ia, "ESTADO INICIAL", args.all_labels)
    near_b = render(b, highlight, args.radius, ib, "ESTADO FINAL", args.all_labels)
    csvfile = out / "all_atom_indices.csv"
    fields = ["index0_python", "index1_humano", "species", "selected",
              "x_initial_A", "y_initial_A", "z_initial_A",
              "x_final_A", "y_final_A", "z_final_A",
              "dx_A", "dy_A", "dz_A", "displacement_A"]
    records = []
    for i in range(len(a)):
        p0, p1 = np.asarray(a[i].coords), np.asarray(b[i].coords)
        delta = p1 - p0
        records.append({
            "index0_python": i, "index1_humano": i + 1,
            "species": str(a[i].specie), "selected": i in highlight,
            "x_initial_A": round(float(p0[0]), 6),
            "y_initial_A": round(float(p0[1]), 6),
            "z_initial_A": round(float(p0[2]), 6),
            "x_final_A": round(float(p1[0]), 6),
            "y_final_A": round(float(p1[1]), 6),
            "z_final_A": round(float(p1[2]), 6),
            "dx_A": round(float(delta[0]), 6),
            "dy_A": round(float(delta[1]), 6),
            "dz_A": round(float(delta[2]), 6),
            "displacement_A": round(float(np.linalg.norm(delta)), 6),
        })
    with csvfile.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(records)

    def embedded(p):
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
    table_html = "\n".join(
        "<tr class='" + ("mobile" if row["selected"] else "") + "'>" +
        "".join(f"<td>{html.escape(str(row[k]))}</td>" for k in fields) + "</tr>"
        for row in records
    )
    html_text = f"""<!doctype html><html lang="pt-br"><head><meta charset="utf-8">
<title>Comparação de índices atômicos</title>
<style>body{{font:14px system-ui,Arial;margin:20px;color:#222}} img{{width:48%;min-width:460px;vertical-align:top;}}
table{{border-collapse:collapse;width:100%;font-size:12px}} td,th{{border:1px solid #bbb;padding:5px;text-align:right}}
th{{position:sticky;top:0;background:#e9eef3}} tr.mobile{{background:#ffe2da;font-weight:bold}}
small{{color:#555}} .scroll{{max-height:580px;overflow:auto}}</style></head><body>
<h1>Índices atômicos: ANTES e DEPOIS</h1>
<p>Arquivos: <code>{html.escape(str(initial))}</code> e <code>{html.escape(str(final))}</code></p>
<p>Índices usados no Python começam em <b>0</b>. Na nomenclatura humana a numeração começa em <b>1</b>. 
Átomos móveis destacados: <b>{html.escape(str(highlight))}</b>. São mostrados os índices de vizinhos a até {args.radius:.2f} Å.</p>
<img src="{embedded(ia)}" alt="Inicial indexado">
<img src="{embedded(ib)}" alt="Final indexado">
<h2>Lista completa de {len(a)} átomos</h2><small>Use Ctrl+F para encontrar um índice/elemento. Versão CSV: all_atom_indices.csv</small>
<div class="scroll"><table><thead><tr>{''.join('<th>'+html.escape(f)+'</th>' for f in fields)}</tr></thead>
<tbody>{table_html}</tbody></table></div></body></html>"""
    htmlfile = out / "comparacao_indices.html"
    htmlfile.write_text(html_text, encoding="utf-8")
    print(f"{len(a)} atomos; indices_moveis={highlight}; indices_rotulados_inicial={len(near_a)} final={len(near_b)}")
    print(f"HTML={htmlfile}\nCSV={csvfile}\nPNG={ia}\nPNG={ib}")


if __name__ == "__main__":
    main()
