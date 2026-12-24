"""Step 7b (revision R1.13, R2.1): benchmark tables generated from data/benchmarks/barocaloric_benchmarks.csv.

Outputs (fragments for the author's .tex files; nothing here edits a .tex file):
  manuscript/tables/tabS_benchmark_flags.tex   SM table: every benchmark row with ΔS_t, dT/dP, h, density and the
                                               measured reversible |ΔS| (with the pressure), each value followed by its
                                               verification flag, a reference column (DOI -> key in manuscript/refs.bib),
                                               notes, and the flag legend. A tabular to be \\input inside a table
                                               environment (needs booktabs).
  manuscript/tables/tab2_reversible_column.txt plain rows for the new Table 2 column (R2.1): for each Table 2 material the
                                               measured |ΔS_rev| maximum and the pressure where it is reached
                                               (dSrev_max_J_kgK, P_at_dSrev_GPa) with their flags; "n.v." where the source
                                               shows no reversible value. The CrN rows are predictions (model-dependent),
                                               read from results/step3_montecarlo.txt and results/step6_field_uniaxial.txt.
  results/step7b_benchmark_tables.txt          summary and checks.

Flags (CSV column verification_flags): S stated in the text or a table of the primary source; F read from a figure;
D derived (e.g. a density from lattice parameters); C compiled from a secondary table; n.v. not verified in the
primary source. Cell texts are taken from the CSV verbatim, with only typographic conversion (≈, ±, →, subscripts).
"""
from pathlib import Path
import csv
import re

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/benchmarks/barocaloric_benchmarks.csv"
BIB = ROOT / "manuscript/refs.bib"
# In the public repository (no manuscript/ folder) the tables go to results/tables and cite by DOI.
OUT = ROOT / "manuscript/tables" if (ROOT / "manuscript").is_dir() else ROOT / "results/tables"
QTY = {"dSt": "dSt_J_kgK", "dTdP": "dTdP_K_GPa", "h": "h_K", "rho": "rho_g_cm3", "dSrev": "dSrev_max_J_kgK"}
LEGEND = ("Flags: S, stated in the text or a table of the primary source; F, read from a figure; D, derived "
          "(e.g. a density from lattice parameters or from a per-volume value); C, compiled from a secondary table; "
          "n.v., not verified in the primary source.")
# Notes printed under the SM table, written for publication (CSV material-name prefix -> LaTeX). The CSV keeps the
# full audit trail in its verification_flags and anchor columns; only these neutral provenance notes are printed.
PUBLIC_NOTES = {
    "Ni49.26Mn36.08In14.66": r"$\Delta S_\mathrm{t} = 27\pm3$~J\,kg$^{-1}$\,K$^{-1}$ is not confirmed in the published "
                             r"full text; $dT/dP$ as compiled by Boldrin \textit{et al.} \cite{Boldrin2021}.",
    "NPG": r"$h \approx 15$~K between the heating and cooling start temperatures (figure~1a of the source) and "
           r"$\approx 24$~K between the peaks; Boldrin \textit{et al.} compile 25~K \cite{Boldrin2021}.",
    "(NH4)2SO4": r"$\Delta S_\mathrm{t}$ of the first-order step (130~J\,kg$^{-1}$\,K$^{-1}$ for the whole anomaly); "
                 r"$h \approx 6$~K from the stated heating and cooling midpoints, 3~K as compiled by Boldrin "
                 r"\textit{et al.} \cite{Boldrin2021}.",
    "Ni0.85Fe0.15S": r"$h$ from a secondary compilation, not found in the primary source. The source states a total "
                     r"barocaloric $\Delta S$ of 52.8~J\,kg$^{-1}$\,K$^{-1}$ at 0.10~GPa in its abstract, not a transition "
                     r"entropy; not in table~2 or figure~1 of the main text.",
}

# Table 2 rows (manuscript order) -> CSV material name prefix. Ni0.85Fe0.15S is not in Table 2 (no verified ΔS_t).
TABLE2 = [("Mn3GaN", "Mn3GaN"), ("Mn3NiN", "Mn3NiN"), ("Fe49Rh51", "Fe49Rh51"), ("MnCoGeB0.03", "MnCoGeB0.03"),
          ("Ni-Mn-In", "Ni49.26Mn36.08In14.66"), ("neopentylglycol", "NPG"),
          ("(MnNiSi)0.62(FeCoGe)0.38", "(MnNiSi)0.62(FeCoGe)0.38"), ("NdCu3Fe4O12", "NdCu3Fe4O12"),
          ("Fe3(bntrz)6(tcnset)6", "Fe3(bntrz)6(tcnset)6"), ("(NH4)2SO4 (first-order step)", "(NH4)2SO4")]


def split_top(s, sep=";"):
    """Split on `sep` outside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch == "(") - (ch == ")")
        if ch == sep and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def strip_paren(s):
    out, depth = "", 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            out += ch
    return out


def parse_flags(text):
    """-> ({quantity: code string such as 'S', 'F/C', 'n.v.'}, {quantity: detail}, [general notes])."""
    codes, detail, notes = {}, {}, []
    for tok in split_top(text):
        if tok == "all S":
            codes.update({q: "S" for q in QTY}); continue
        m = re.match(r"(dSt|dTdP|h|rho|dSrev)\s+(.*)$", tok)
        if not m:
            notes.append(tok); continue
        q, rest = m.groups()
        found = re.findall(r"(?<![\w.])(S|F|D|C|n\.v\.)(?![\w])", strip_paren(rest))
        codes[q] = "/".join(dict.fromkeys(found)) if found else rest
        if "(" in rest:
            detail[q] = rest
    return codes, detail, notes


def doi_keys():
    keys = {}
    if not BIB.exists():
        return keys
    for m in re.finditer(r"@\w+\{(\w+),.*?DOI=\{([^}]+)\}", BIB.read_text(), flags=re.S):
        keys[m.group(2).lower()] = m.group(1)
    return keys


def tex_escape(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def tex_text(s):
    """CSV text -> LaTeX text: escape, then ≈, ±, arrows, number ranges and signs."""
    s = tex_escape(s)
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", s)                      # keep ISO dates as they are
    for i, d in enumerate(dates):
        s = s.replace(d, f"@DATE{i}@", 1)
    s = s.replace("<->", r"$\leftrightarrow$").replace("->", r"$\to$").replace("+-", r"$\pm$")
    s = re.sub(r"~(?=\s?\d)", r"$\\approx$", s)
    s = s.replace("~", r"$\sim$")
    s = re.sub(r"(?<=\d)-(?=\d)", "--", s)                       # ranges 20-25 -> 20--25
    s = re.sub(r"(?<![\w$-])-(?=\d)", r"$-$", s)                  # signs -65 -> $-$65
    s = re.sub(r"(?<![\w$])\+(?=\d)", r"$+$", s)
    for i, d in enumerate(dates):
        s = s.replace(f"@DATE{i}@", d)
    return s


JARGON = ((r"\bdSt\b", r"$\\Delta S_\\mathrm{t}$"), (r"\bdSrev\b", r"$|\\Delta S_\\mathrm{rev}|$"), (r"\bdS\b", r"$\\Delta S$"),
          (r"\bdTdP\b", r"$dT/dP$"), (r"^h\b", r"$h$"), (r"^rho\b", r"$\\rho$"))


def note_text(s):
    """A flag-detail or note string from the CSV, with the CSV's quantity names written as symbols."""
    s = tex_text(s)
    for a, b in JARGON:
        s = re.sub(a, b, s)
    return s


def tex_formula(name):
    """Mn3GaN -> Mn$_{3}$GaN; leaves words such as 'NPG (neopentylglycol)' alone."""
    s = re.sub(r"(?<=[A-Za-z)])(\d+(?:\.\d+)?)", r"$_{\1}$\\allowbreak{}", tex_escape(name))
    return re.sub(r"(\\allowbreak\{\})+$", "", s)


def cell(value, code):
    v = value.strip()
    if v in ("", "n.v."):
        return "n.v."
    return f"{tex_text(v)}$^{{\\mathrm{{{code or '?'}}}}}$"


def r0(x):
    """Round half up to an integer (36.5 -> 37), as quoted in the text."""
    return str(int(float(x) + 0.5))


def results_value(path, header_start, line_re):
    """Find `line_re` inside the block whose '== ' header starts with header_start; return the match."""
    block = None
    for line in (ROOT / path).read_text().splitlines():
        if line.startswith("== "):
            block = line[3:]
        elif block is not None and block.startswith(header_start):
            m = re.search(line_re, line)
            if m:
                return m
    raise ValueError(f"{header_start!r} / {line_re!r} not found in {path}")


def main():
    rows = list(csv.DictReader(CSV.open(newline="")))
    keys = doi_keys()
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    def out(s=""):
        print(s); log.append(s)
    out("Step 7b — benchmark tables from data/benchmarks/barocaloric_benchmarks.csv")
    out(f"{len(rows)} benchmark rows; refs.bib keys found for "
        f"{sum(r['source_doi'].lower() in keys for r in rows)} of {len(rows)} DOIs")

    # ---------------------------------------------------------------- (i) SM flag table
    tex = ["% Generated by code/step7b_benchmark_tables.py from data/benchmarks/barocaloric_benchmarks.csv.",
           "% Do not edit by hand: change the CSV and re-run. Needs booktabs and array (siunitx loads array);",
           "% \\input it inside a table environment.",
           r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{" + "".join(r">{\raggedright\arraybackslash}p{%scm}" % w
                                         for w in ("2.95", "2.15", "2.0", "2.6", "1.45", "2.0", "0.9")) + "}",
           r"\toprule",
           r"Material & $\Delta S_\mathrm{t}$ (J\,kg$^{-1}$\,K$^{-1}$) & $dT/dP$ (K\,GPa$^{-1}$) & $h$ (K) & "
           r"$\rho$ (g\,cm$^{-3}$) & $|\Delta S_\mathrm{rev}|_\mathrm{max}$ (J\,kg$^{-1}$\,K$^{-1}$) at $P$ (GPa) & Ref. \\",
           r"\midrule"]
    notes, flag_count = [], {}
    for k, r in enumerate(rows):
        codes, detail, gen = parse_flags(r["verification_flags"])
        mark = chr(ord("a") + len(notes))
        pub = next((v for k, v in PUBLIC_NOTES.items() if r["material"].startswith(k)), None)
        extra = [pub] if pub else []
        for q in QTY:
            if r[QTY[q]].strip() not in ("", "n.v."):
                flag_count[codes.get(q, "?")] = flag_count.get(codes.get(q, "?"), 0) + 1
        dsrev = "n.v." if r["dSrev_max_J_kgK"].strip() == "n.v." else \
            f"{cell(r['dSrev_max_J_kgK'], codes.get('dSrev'))} at {tex_text(r['P_at_dSrev_GPa'])}"
        key = keys.get(r["source_doi"].lower())
        ref = f"\\cite{{{key}}}" if key else tex_escape(r["source_doi"])
        name = tex_formula(r["material"]) + (f"$^{{\\mathrm{{({mark})}}}}$" if extra else "")
        if extra:
            notes.append(f"({mark}) {tex_formula(r['material'])}: " + " ".join(extra))
        tex.append(" & ".join([name, cell(r["dSt_J_kgK"], codes.get("dSt")), cell(r["dTdP_K_GPa"], codes.get("dTdP")),
                               cell(r["h_K"].rstrip("?"), codes.get("h")), cell(r["rho_g_cm3"], codes.get("rho")), dsrev, ref]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", "", r"\smallskip", r"\parbox{\linewidth}{\raggedright\scriptsize " +
            tex_text(LEGEND) + " Signed slopes as in the sources (negative: inverse barocaloric effect). "
            r"Notes: " + " ".join(notes) + "}"]
    (OUT / "tabS_benchmark_flags.tex").write_text("\n".join(tex) + "\n")
    out(f"(i) manuscript/tables/tabS_benchmark_flags.tex: {len(rows)} rows, {len(notes)} notes; flags on the "
        "non-n.v. values: " + ", ".join(f"{c} {n}" for c, n in sorted(flag_count.items())))

    # ---------------------------------------------------------------- (ii) Table 2 reversible column
    by = {r["material"]: r for r in rows}
    find = lambda prefix: next(v for k, v in by.items() if k.startswith(prefix))
    lines = ["# Table 2, new column (R2.1): measured reversible isothermal entropy change, its largest value and the pressure",
             "# where it is reached. Generated by code/step7b_benchmark_tables.py from data/benchmarks/barocaloric_benchmarks.csv",
             "# (benchmarks) and results/step3_montecarlo.txt, results/step6_field_uniaxial.txt (CrN, predicted).",
             "# n.v.: the source shows no reversible value (the note gives the largest first-application value).",
             "# " + LEGEND,
             "material\tdSrev_max_J_kgK\tP_at_dSrev_GPa\tflag\tnote"]
    for label, prefix in TABLE2:
        r = find(prefix)
        codes, _, _ = parse_flags(r["verification_flags"])
        if r["dSrev_max_J_kgK"].strip() == "n.v.":
            hit = [t for t in split_top(r["anchors"]) if re.search(r"max \|dS\|=|saturates at", t)]
            lines.append(f"{label}\tn.v.\tn.v.\tn.v.\treversibility not shown" + (f" (CSV anchor: {hit[0]})" if hit else ""))
        else:
            lines.append(f"{label}\t{r['dSrev_max_J_kgK']}\t{r['P_at_dSrev_GPa']}\t{codes.get('dSrev', '?')}\tmeasured")
    # CrN: predicted, model-dependent (cross-branch construction, whole anomaly, rigid shift; median and 68 %).
    pat = r"P = {p} GPa: \|ΔS_rev\| median\s+([\d.]+) J/kg/K \(68 %: ([\d.]+)-([\d.]+)"
    for setname, label in (("Chaussy, wide slope prior", "CrN, hydrostatic, Chaussy set (calorimetric)"),
                           ("Browne, wide slope prior", "CrN, hydrostatic, Browne set (spin-only)")):
        for p, tag in (("0.60", "within the measured T_N(P) range"), ("1.00", "boundary extrapolated beyond 0.98 GPa")):
            m = results_value("results/step3_montecarlo.txt", setname, pat.format(p=p))
            lines.append(f"{label}\t{r0(m.group(1))} ({r0(m.group(2))}-{r0(m.group(3))})\t{float(p):.1f}\t"
                         f"predicted, model-dependent\tmedian (68 %), results/step3_montecarlo.txt, {setname}; {tag}")
    m = results_value("results/step6_field_uniaxial.txt", "Chaussy set, uniaxial",
                      r"σ = 0.50 GPa: \|ΔS_rev\| median\s+([\d.]+) J/kg/K \(68 %: ([\d.]+)-([\d.]+)")
    lines.append(f"CrN, uniaxial <110>, Chaussy set\t{r0(m.group(1))} ({r0(m.group(2))}-{r0(m.group(3))})\t"
                 "0.5 (stress)\tpredicted, model-dependent\tsingle-domain Clausius–Clapeyron estimate; median (68 %), "
                 "results/step6_field_uniaxial.txt")
    (OUT / "tab2_reversible_column.txt").write_text("\n".join(lines) + "\n")
    out("(ii) manuscript/tables/tab2_reversible_column.txt:")
    for l in lines[5:]:
        out("   " + l.replace("\t", " | "))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/step7b_benchmark_tables.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
