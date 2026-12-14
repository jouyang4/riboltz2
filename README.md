# RiBoltz2

| notebook | runtime | colab |
|---|---|---|
| RiBoltz2.ipynb | GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jouyang4/riboltz2/blob/main/notebooks/RiBoltz2.ipynb) |
| RiBoltz2_screen.ipynb | GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jouyang4/riboltz2/blob/main/notebooks/RiBoltz2_screen.ipynb) |
| RiBoltz2_paper.ipynb | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jouyang4/riboltz2/blob/main/notebooks/RiBoltz2_paper.ipynb) |

## Install

```bash
git clone https://github.com/jouyang4/riboltz2
cd riboltz2
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[predict]"
source .venv/bin/activate
```

## Run

```bash
riboltz2 run --binder-uniprot P23305 --reference ecoli_70s --anchor uS12 --out out/yiga
riboltz2 run --binder-sequence MSEQNNTEMTFQIQRIYTKDISFEAPNAPHVFQKDWKD --reference human_40s --anchor P23396 --contacts 108,116,117,148 --out out/custom
riboltz2 run --binder-uniprot Q05580 --reference yeast_disome --anchor P38011 --out out/hel2_custom
riboltz2 run --binder-uniprot P23305 --pdb 7K00 --anchor uS12 --out out/yiga_pdb
riboltz2 run --preset hel2_disome_6i7o --out out/hel2
riboltz2 anchors --pdb 6I7O
riboltz2 presets
riboltz2 jobs --input jobs/cue2.json --output out/cue2_jobs.json
riboltz2 predict --jobs out/cue2_jobs.json --out out/cue2 --resume
riboltz2 features --pred-dir out/yiga/final/prediction --binder-chain E --out out/yiga/features.csv
riboltz2 classify --features out/yiga/features.csv --out out/yiga/scores.csv
riboltz2 sites --uniprot P23305 --ribosome ecoli --bundle ribo_ppi_segment_bundle_v15.joblib --out out/sites.csv
```

| output | chains / columns |
|---|---|
| `OUT/final/<run_id>__seed<seed>_<PDB>.cif.gz` | <PDB> + full_chain |
| `OUT/final/prediction/<run_id>__seed<seed>.cif` | boltz context + binder_chain |
| `OUT/summary.csv` | run_id, seed, full_cif, full_chain, full_context_rmsd, cif, binder_chain, plddt, ptm, iptm, context_rmsd_final |
| `OUT/runs/<run_id>/` | job.json, template.cif, job.yaml |

| --reference | pdb | emdb | path | organism | state | resolution_A |
|---|---|---|---|---|---|---|
| `human_disome` | [7QVP](https://www.rcsb.org/structure/7QVP) |  |  | *Homo sapiens* | disome | 3.0 |
| `human_80s` | [6QZP](https://www.rcsb.org/structure/6QZP) |  |  | *Homo sapiens* | 80S | 2.9 |
| `human_40s` | [7R4X](https://www.rcsb.org/structure/7R4X) |  |  | *Homo sapiens* | 40S | 2.15 |
| `yeast_disome` | [6I7O](https://www.rcsb.org/structure/6I7O) |  |  | *Saccharomyces cerevisiae* | disome | 5.3 |
| `yeast_80s` | [6T4Q](https://www.rcsb.org/structure/6T4Q) |  |  | *Saccharomyces cerevisiae* | 80S | 2.6 |
| `ecoli_disome` | [7QG8](https://www.rcsb.org/structure/7QG8) + [7QGH](https://www.rcsb.org/structure/7QGH) | [EMD-13952](https://www.ebi.ac.uk/emdb/EMD-13952) | `src/riboltz2/references/ecoli_disome_7QG8_7QGH.cif.gz` | *Escherichia coli* | disome | 3.97/4.48 |
| `ecoli_70s` | [7K00](https://www.rcsb.org/structure/7K00) |  |  | *Escherichia coli* | 70S | 1.98 |

| --preset | binder_uniprot | binder_mutations | template_rcsb | anchor | hard_clamp | n_iterations |
|---|---|---|---|---|---|---|
| `hel2_disome_6i7o` | Q05580 |  | 6I7O | P38011 | True | 0 |
| `hel2_lpxg_disome_6i7o` | Q05580 | L462G,L501G,L576G | 6I7O | P38011 | True | 0 |
| `eif2a_40s_7r4x` | Q9BY44 |  | 7R4X | P23396 | True | 1 |
| `cue2_rqcplus_wt_smr_mrna_bias` | P36075 |  | 6I7O | P05750 | True | 2 |
| `cue2_rqcplus_wt` | P36075 |  | 6I7O | P05750 | True | 2 |
| `cue2_rqcplus_w122a` | P36075 | W122A | 6I7O | P05750 | True | 2 |
| `cue2_rqcplus_wt_es10_clamp` | P36075 |  | 6I7O | P05750 | True | 2 |
| `cue2_rqcminus_wt_ubiquitinated_es7` | P36075 |  | 6I7O | P05750 | True | 2 |
| `ddx3x_us17_40s` | O00571 |  | 7R4X | P62280 | True | 2 |
| `yiga_us12_7k00` | P23305 |  | 7K00 | L | True | 1 |

## Structures

| case | condition | n | binder_mutations | template_rcsb | chain | context_rmsd_A | MB | path | prediction |
|---|---|---|---|---|---|---|---|---|---|
| cue2 | cue2_rqcminus_wt_ubiquitinated_es7 | 20 |  | 6I7O | Cue2 | 0.000-0.000 | 141.3 | [structures/cue2/cue2_rqcminus_wt_ubiquitinated_es7](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcminus_wt_ubiquitinated_es7) | [structures/cue2/cue2_rqcminus_wt_ubiquitinated_es7/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcminus_wt_ubiquitinated_es7/prediction) |
| cue2 | cue2_rqcplus_w122a | 20 | W122A | 6I7O | Cue2 | 0.000-0.007 | 141.3 | [structures/cue2/cue2_rqcplus_w122a](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_w122a) | [structures/cue2/cue2_rqcplus_w122a/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_w122a/prediction) |
| cue2 | cue2_rqcplus_wt | 20 |  | 6I7O | Cue2 | 0.000-0.000 | 141.3 | [structures/cue2/cue2_rqcplus_wt](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_wt) | [structures/cue2/cue2_rqcplus_wt/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_wt/prediction) |
| cue2 | cue2_rqcplus_wt_es10_clamp | 20 |  | 6I7O | Cue2 | 0.000-0.000 | 141.3 | [structures/cue2/cue2_rqcplus_wt_es10_clamp](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_wt_es10_clamp) | [structures/cue2/cue2_rqcplus_wt_es10_clamp/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_wt_es10_clamp/prediction) |
| cue2 | cue2_rqcplus_wt_smr_mrna_bias | 20 |  | 6I7O | Cue2 | 0.000-0.000 | 141.3 | [structures/cue2/cue2_rqcplus_wt_smr_mrna_bias](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_wt_smr_mrna_bias) | [structures/cue2/cue2_rqcplus_wt_smr_mrna_bias/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/cue2/cue2_rqcplus_wt_smr_mrna_bias/prediction) |
| eif2a | eif2a_semifree_rps3_7r4x | 5 |  | 7R4X | eIF2A | 0.482-0.520 | 7.4 | [structures/eif2a/semifree](https://github.com/jouyang4/riboltz2/tree/main/structures/eif2a/semifree) | [structures/eif2a/semifree/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/eif2a/semifree/prediction) |
| eif2a | eif2a_us3_40s_poc | 1 |  | 7R4X | eIF2A | 0.000-0.000 | 1.5 | [structures/eif2a/clamped](https://github.com/jouyang4/riboltz2/tree/main/structures/eif2a/clamped) | [structures/eif2a/clamped/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/eif2a/clamped/prediction) |
| eif2a | fig4a_eif2a_us3_40s_poc_seed_42 | 1 |  | 7R4X | E |  | 10.3 | [structures/eif2a](https://github.com/jouyang4/riboltz2/tree/main/structures/eif2a) |  |
| hel2 | lpxg | 10 | L462G;L501G;L576G | 6I7O | Hel2 | 0.000-0.000 | 71.0 | [structures/hel2/lpxg](https://github.com/jouyang4/riboltz2/tree/main/structures/hel2/lpxg) | [structures/hel2/lpxg/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/hel2/lpxg/prediction) |
| hel2 | wt | 10 |  | 6I7O | Hel2 | 0.000-0.000 | 71.0 | [structures/hel2/wt](https://github.com/jouyang4/riboltz2/tree/main/structures/hel2/wt) | [structures/hel2/wt/prediction](https://github.com/jouyang4/riboltz2/tree/main/structures/hel2/wt/prediction) |

## Paper

```bash
uv pip install --python .venv/bin/python -e ".[analysis]"
python analysis/reproduce.py
python analysis/confidence_models/train.py
python analysis/benchmark/build_dataset.py
python analysis/benchmark/score.py --help
```

| path | paper |
|---|---|
| `analysis/fig1.py` | Fig 1d, Fig S1 |
| `analysis/fig2.py` | Fig 2b, 2c, 2g, Fig S2 |
| `analysis/fig3.py` | Fig 3f |
| `analysis/fig4.py` | Fig 4a |
| `analysis/fig5.py` | Fig 5a-e, Fig S3 |
| `analysis/table1.py` | Table 1 |
| `analysis/benchmark/` | Fig 1d, Fig S1 |
| `analysis/confidence_models/train.py` | Fig 5, Fig S3 |
| `analysis/transplant.py` | structures/ |

## Release v1.0.0

| file | MB | sha256 |
|---|---|---|
| [predictions_hardclamp.zip](https://github.com/jouyang4/riboltz2/releases/download/v1.0.0/predictions_hardclamp.zip) | 130.6 | `ab6a87b0066d71f6` |
| [predictions_neg_so_far.zip](https://github.com/jouyang4/riboltz2/releases/download/v1.0.0/predictions_neg_so_far.zip) | 88.5 | `443ce2e4c468c91d` |
| [ribo_ppi_segment_bundle_v15.joblib](https://github.com/jouyang4/riboltz2/releases/download/v1.0.0/ribo_ppi_segment_bundle_v15.joblib) | 80.1 | `893ad5c8536fd042` |

## Citation

```bibtex
@article{ouyang2026riboltz2,
  title = {Predicting the structure of proteins on the ribosome with RiBoltz2},
  author = {Ouyang, Jonathan R. and Green, Rachel and Buskirk, Allen R.},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.12.05.771587},
  url = {https://www.biorxiv.org/content/10.64898/2026.12.05.771587v1}
}
```
