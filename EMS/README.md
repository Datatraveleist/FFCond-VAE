# FFCond-VAE · EMS

EMS is the energetic-molecule branch. It is intentionally separate from `../JAK1`: its fragmentation protects energetic functional groups, its assembly applies energetic-domain connection rules, and its 493-entry vocabulary, ranker and VAE weights are not compatible with JAK1 artifacts.

## Included core functionality

- EMS vocabulary construction and preprocessing
- Formula-grouped fragment-ranker training
- FFCond-VAE training
- Formula-conditioned isomer generation

## Setup

EMS uses the [VNGNN environment](../README.md#environment) with Python 3.11.14, RDKit 2026.3.3 and PyTorch 2.7.1. From the `EMS/` directory, create the environment once, then activate it:

```bash
conda env create -f ../environment.yml
conda activate VNGNN
```

If `VNGNN` already exists, skip the creation step. Run the following commands from `EMS/`.

## Train the generator

### 1. Build the vocabulary and preprocess training molecules

```bash
mkdir -p runs
python scripts/build_vocab.py -i data/data.txt -o runs/vocab.txt \
  --smiles2frags runs/smiles2frags.json \
  --frag_count runs/fragment_count.tsv \
  --failed runs/build_vocab_failed.txt

python scripts/preprocess.py -t data/train.txt -o runs/trees -n 1 -j 1
```

### 2. Train the fragment ranker

[`fragment_ranker_pipeline.py`](fragcond_vae/generation/fragment_ranker_pipeline.py) reads `runs/vocab.txt` (one fragment SMILES per line) and `runs/smiles2frags.json` (each molecule's SMILES mapped to its fragments). Both files come from `data/data.txt` via `build_vocab.py`. 

```bash
python -m fragcond_vae.generation.fragment_ranker_pipeline train \
  --vocab runs/vocab.txt \
  --mapping runs/smiles2frags.json \
  --output-dir runs/ranker \
  --cache-dir runs/cache
```

`runs/ranker/formula_split.csv` records the split assignments. `runs/ranker/fragment_ranker.joblib` contains the trained ranker used during generation.

### 3. Train the VAE

The VAE uses the trees built from `data/train.txt` in step 1. The ranker split does not create or modify `train.txt` or `test.txt`.

```bash
python scripts/train.py \
  --train runs/trees \
  --vocab runs/vocab.txt \
  --save_dir runs/vae \
  --epochs 50
```

## Generate isomers

```bash
python scripts/generate_isomers.py \
  --formula C2N6O6 \
  --vocab runs/vocab.txt \
  --checkpoint runs/vae/checkpoint_final.pt \
  --fragment-ranker-model runs/ranker/fragment_ranker.joblib \
  --fragment-cache-dir runs/cache \
  --output-dir runs/generated
```

`--formula` writes `runs/generated/single_generated_formula_isomers.csv`. For batch mode, replace `--formula C2N6O6` with `--formula-file formulas.txt` (one formula per line) or a CSV with a `Formula` column. Batch mode writes `runs/generated/all_generated_isomers.csv`. Use a new output directory or `--no-skip-completed` when changing models or sampling settings.

The output is filtered for RDKit validity and exact elemental composition. Generation is stochastic and non-exhaustive. Large formulas may require substantial enumeration time and memory.
