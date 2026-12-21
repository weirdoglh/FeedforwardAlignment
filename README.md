# FeedforwardAlignment

Do neurons that receive similar inputs also send similar outputs? We compare
each hidden neuron's incoming with its outgoing connections, one neuron at a
time (first order) or one pair at a time (second order), in trained networks
(MLPs on MNIST, deep MLPs, ResNet-50) and in five connectomes (*C. elegans*
hermaphrodite and male, FlyWire, the *Drosophila* male CNS, MICrONS).

This repository holds the code, the processed results and the figures of the
paper: Figs. 1–7 and Supplementary Figs. S1–S6.

```text
code/figN/         Figure N: figure.py draws it, the other scripts make processed/figN/
code/supp/         Supp. Fig. SN: suppN_*.py draws it, suppN_*_prepare.py make processed/suppN/
code/simulations/  training runs and connectome baselines
code/data_prep/    conversion of the downloaded connectomes
lib/               shared library
processed/         processed results, one folder per figure
figures/           main/Fig1-7 and supp/FigS1-S6 (.pdf, .png, .svg)
```

## Setup

```bash
pip install -r requirements.txt     # Python >= 3.12
# or: conda env create -f environment.yml   (macOS arm64)
```

Run every script from the repository root.

## Drawing the figures

Each figure is drawn from `processed/` alone:

```bash
for n in 1 2 3 4 5 6 7; do python code/fig$n/figure.py; done
for s in supp1_hidden1 supp2_rndlab supp3_dfa supp4_orbit supp5_global_k supp6_baselines; do
  python code/supp/$s.py; done
```

## Recomputing from the raw data

**1. Data.** Download into `data/` (not in the repository), under the names given, then convert the connectomes.

| dataset | source | place in |
| --- | --- | --- |
| MNIST, FashionMNIST, USPS | downloaded automatically by torchvision | `data/` |
| ResNet-50 | Hugging Face `microsoft/resnet-50`, `model.safetensors` | `data/resnet50/` |
| *C. elegans* | [openworm/ConnectomeToolbox](https://github.com/openworm/ConnectomeToolbox) `cect/data/`: Cook et al. 2019 SI 5 (July 2020 correction) as `cook2019_SI5_corrected_July2020.xlsx`; Wang et al. 2024 eLife Supp. Files 2–3, `elife-95402-supp2-v1.xlsx` and `elife-95402-supp3-v1.xlsx` | `data/celegans/` |
| FlyWire v783 | Zenodo [10.5281/zenodo.10676866](https://doi.org/10.5281/zenodo.10676866): `proofread_connections_783.feather` as `connections.feather`, `proofread_root_ids_783.npy` as `root_ids.npy`; [flywire_annotations](https://github.com/flyconnectome/flywire_annotations) v3.1.0 as `annotations_v3.1.0.tsv` | `data/flywire/` |
| Male CNS v1.0 | [male-cns.janelia.org/download](https://male-cns.janelia.org/download/), flat connectome: traced-only weights and body neurotransmitters, as `connectome-weights-traced.feather` and `body-neurotransmitters.feather` | `data/malecns/` |
| MICrONS minnie65 v1507 | `storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v1507/`: `connections_with_nuclei.csv.gz` as `conn1507/connections.csv.gz`; `proofreading_status_and_strategy_merged.csv.gz` and `aibs_metamodel_celltypes_v661_merged.csv.gz`, each with its header CSV saved beside it as `<name>.header` | `data/microns/` |

```bash
python code/data_prep/celegans_edgelist.py
python code/data_prep/celegans_cells_nt.py
python code/data_prep/microns_edges.py
python code/data_prep/malecns_neuropils.py <syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather>
```

**2. Simulate.** Runs go to `runs/`, and a run that is already there is reused.

```bash
S10="--seeds 0 1 2 3 4 5 6 7 8 9"
python code/simulations/mlp/train_grid.py --grid activation --epochs 20 --save-every 1 $S10   # Figs. 2-4, 7, S1, S5
python code/simulations/mlp/train_grid.py --grid activation --epochs 100 --seeds 0 1 2 3 4    # Fig. 3, S2
python code/simulations/mlp/train_grid.py --grid feedback   --epochs 20 --save-every 1 $S10   # Fig. 3
python code/simulations/mlp/train_grid.py --grid eprop      --epochs 20 --save-every 1 $S10   # Figs. 3, 7, S3, S5
python code/simulations/mlp/train_grid.py --grid fig4       --epochs 20 --save-every 1 $S10   # Figs. 4, 7, S4, S5
for g in fig5a_size fig5a_density inputdist init init_scale; do                               # Fig. 5
  python code/simulations/mlp/train_grid.py --grid $g --epochs 20 --save-every 20 --seeds 0 1 2 3 4; done
python code/simulations/conv/resnet50_cosine.py                                               # Fig. 5
python code/simulations/conv/resnet50_quadratic.py                                            # Fig. 5
python code/fig6/deep.py                                                                      # Fig. 6 (slow; see --list, --job)
python code/simulations/connectome/null_spread.py --celegans --celegans-male --flywire --malecns --microns   # Figs. 7, S5, S6
python code/simulations/connectome/mc_disjoint.py --flywire --malecns                         # Figs. 7, S6
```

**3. Process**, in this order:

```bash
python code/fig2/alignment_controls.py && python code/fig2/prepare.py && python code/fig2/graded.py
python code/fig3/feedback_alignment.py && python code/fig3/prepare.py
python code/fig4/orbit.py && python code/fig4/prepare.py && python code/fig4/prepare.py --seeds
python code/fig5/prepare_a.py && python code/fig5/prepare_b.py && python code/fig5/prepare_c.py
python code/fig6/prepare.py
python code/fig7/prepare_whole.py && python code/fig7/rewired.py && python code/fig7/prepare.py
for s in supp1_hidden1 supp2_rndlab supp3_dfa supp4_orbit supp5_sizes supp5_global_k \
         supp6_rewired_block supp6_baselines supp6_scatter; do
  python code/supp/${s}_prepare.py; done
```

`deep.py` writes Fig. 6's runs to `processed/fig6/runs/` directly.

**4. Draw**, as above.

## License

MIT; see [LICENSE](LICENSE).
