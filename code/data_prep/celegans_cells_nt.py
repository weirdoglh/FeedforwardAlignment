"""Each worm neuron and its transmitter.

    python code/data_prep/celegans_cells_nt.py      # needs openpyxl

Reads, from data/celegans/:

  elife-95402-supp2-v1.xlsx   Wang et al. 2024, eLife 13:RP95402, Supplementary
                              File 2: every hermaphrodite neuron's
                              transmitter(s), from knock-in reporter alleles.
  elife-95402-supp3-v1.xlsx   Supplementary File 3: the male-specific neurons.

Writes ``herm_cells_nt.csv`` and ``male_cells_nt.csv``: Cell, transmitter.
The cells listed are the neurons each sex's readings are taken on
(``null_spread.population``). The transmitter is the first one Wang et al.
list, the neuron's principal one; co-transmitters are dropped, and orphans
(no known transmitter) are left blank. Sex-shared neurons take the
hermaphrodite table in both sexes.
"""

import os
import re

import pandas as pd

#: data/celegans/, where the downloaded tables are and the CSVs go.
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    os.pardir, os.pardir, "data", "celegans")

TRANSMITTER = {"ACh": "ACh", "Glu": "Glu", "GABA": "GABA", "DA": "DA",
               "5-HT": "5-HT", "octopamine": "OA", "betaine": "betaine"}


def norm(cell):
    """VA01 and VA1 are one cell: the sources disagree on the zero."""
    return re.sub(r"^([A-Z]+)0(\d)$", r"\1\2", str(cell).strip())


def transmitter(text):
    """The principal transmitter, without Wang et al.'s markers for a new
    or dim call; ``None`` for an orphan."""
    t = re.sub(r"[*]|\s*-\s*NEW|\s*\((new|uptake)\)", "", str(text)).strip()
    return TRANSMITTER.get(t.split(" ")[0])


def wang(sheet):
    v = pd.read_excel(os.path.join(HERE, sheet), header=None)
    head = v.index[v[2].astype(str).str.strip() == "Neuron"][0]
    col = v.loc[head].tolist().index("Neurotransmitter(s)")
    rows = []
    for i in range(head + 1, len(v)):
        r = v.loc[i]
        #: A row without a neuron is a section heading or blank.
        if pd.isna(r[2]):
            continue
        #: "DX1/2" is two cells, DX1 and DX2.
        m = re.fullmatch(r"([A-Z]+)(\d)/(\d)", str(r[2]).strip())
        cells = ([m.group(1) + m.group(2), m.group(1) + m.group(3)] if m
                 else [norm(r[2])])
        rows += [(c, transmitter(r[col])) for c in cells]
    return pd.DataFrame(rows, columns=["Cell", "transmitter"])


def main():
    herm = wang("elife-95402-supp2-v1.xlsx")
    male = pd.concat([herm, wang("elife-95402-supp3-v1.xlsx")])
    for sex, t in (("herm", herm), ("male", male)):
        t = t.drop_duplicates("Cell", keep="last")
        t.to_csv(os.path.join(HERE, f"{sex}_cells_nt.csv"), index=False)
        print(f"{sex}: {len(t)} cells, {t['transmitter'].notna().sum()} "
              f"with a transmitter")


if __name__ == "__main__":
    main()
