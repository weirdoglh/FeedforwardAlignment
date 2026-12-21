"""Turn Cook et al. 2019's SI 5 adjacency matrices into one chemical edge list
per sex.

Each ``* chemical`` sheet is a pre x post matrix: postsynaptic names on row 3
from column D, presynaptic names in column C from row 4, and a cell's weight is
the number of EM serial sections of contact. Blank cells are no connection.
Self-connections are kept, as the published table has them.

Needs openpyxl (in requirements.txt). The CSVs it writes are what
``lib.connectome`` reads.

    python code/data_prep/celegans_edgelist.py      # reads and writes data/celegans/
"""
import csv, os, openpyxl

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      os.pardir, os.pardir, "data", "celegans"))

SRC = "cook2019_SI5_corrected_July2020.xlsx"
wb = openpyxl.load_workbook(SRC, read_only=True, data_only=True)
for sheet, out in (("hermaphrodite chemical", "herm_chemical_edgelist.csv"),
                   ("male chemical", "male_chemical_edgelist.csv")):
    rows = list(wb[sheet].iter_rows(values_only=True))
    post = rows[2]
    edges = []
    for r in rows[3:]:
        if r[2] is None:
            continue
        for j in range(3, len(r)):
            if post[j] is not None and r[j] not in (None, "", 0):
                edges.append((str(r[2]).strip(), str(post[j]).strip(), int(r[j])))
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("Source", "Target", "Weight", "Type"))
        w.writerows((a, b, x, "chemical") for a, b, x in edges)
    nodes = {a for a, _, _ in edges} | {b for _, b, _ in edges}
    print(f"{sheet}: {len(edges)} edges, {len(nodes)} cells, "
          f"{sum(x for _, _, x in edges)} sections -> {out}")

