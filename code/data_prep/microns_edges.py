"""Stream the v1507 connection table and keep every edge that touches a
proofread cell.

The proofread set chooses which neurons are *compared*; their connection
vectors must still reach every partner in the volume, so the filter here is
`pre in S or post in S`, never `pre in S and post in S`.

    python code/data_prep/microns_edges.py      # reads and writes data/microns/
"""
import csv, gzip, os, numpy as np

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      os.pardir, os.pardir, "data", "microns"))

PF = "proofreading_status_and_strategy_merged"
hdr = [l.split(',')[0] for l in open(PF + '.header').read().split('\n') if l.strip()]
i = {h: k for k, h in enumerate(hdr)}
sel = set()
for r in csv.reader(gzip.open(PF + '.csv.gz', 'rt')):
    if not r or r[0] == 'id':
        continue
    if r[i['status_dendrite']] == 't' and r[i['status_axon']] == 't':
        sel.add(int(r[i['pt_root_id']]))
print(f"proofread both arbors : {len(sel)}", flush=True)
np.save('proofread_ids.npy', np.array(sorted(sel), dtype=np.uint64))

out = gzip.open('edges_touching_proofread.csv.gz', 'wt', compresslevel=1)
w = csv.writer(out)
n = kept = zero = 0
with gzip.open('conn1507/connections.csv.gz', 'rt') as fh:
    for line in fh:
        n += 1
        p = line.rstrip('\n').split(',')
        a = int(p[0]); b = int(p[1])
        if a == 0 or b == 0:
            zero += 1
            continue
        if a in sel or b in sel:
            w.writerow((a, b, p[2], p[3]))
            kept += 1
        if n % 20_000_000 == 0:
            print(f"  {n/1e6:.0f}M rows, kept {kept/1e6:.2f}M", flush=True)
out.close()
print(f"TOTAL rows {n}  zero-root rows {zero}  kept {kept}")
