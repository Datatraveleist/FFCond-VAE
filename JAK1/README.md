# FFCond-VAE · JAK1

JAK1 is the branch for molecules from the JAK1 dataset. It is trained separately from `../EMS`. Its original 174-entry fragment vocabulary, ranker and VAE weights are not compatible with EMS artifacts.

## Included core functionality

- JAK1 vocabulary construction and preprocessing
- Formula-grouped fragment-ranker training
- FFCond-VAE training
- Formula-conditioned isomer generation

## Setup

JAK1 uses the [VNGNN environment](../README.md#environment) with Python 3.11.14, RDKit 2026.3.3 and PyTorch 2.7.1. From the `JAK1/` directory, create the environment once, then activate it:

```bash
conda env create -f ../environment.yml
conda activate VNGNN
```

If `VNGNN` already exists, skip the creation step. Run the following commands from `JAK1/`.

## Train the generator

### 1. Build the vocabulary and preprocess training molecules

```bash
mkdir -p runs
python scripts/build_vocab.py -i data/data.txt -o runs/vocab.txt \
  --smiles2frags runs/smiles2frags.json

python scripts/preprocess.py -t data/train.txt --vocab runs/vocab.txt -o runs
```

### 2. Train the fragment ranker

[`fragment_ranker_pipeline.py`](fragcond_vae/generation/fragment_ranker_pipeline.py) reads `runs/vocab.txt` (one fragment SMILES per line) and `runs/smiles2frags.json` (each molecule's SMILES mapped to its fragments). Both files come from `data/data.txt` via `build_vocab.py`.

```bash
python -m fragcond_vae.generation.fragment_ranker_pipeline \
  --vocab runs/vocab.txt \
  --mapping runs/smiles2frags.json \
  --output-dir runs/ranker \
  --cache-dir runs/cache
```

`runs/ranker/formula_split.csv` records the split assignments. `runs/ranker/fragment_ranker.joblib` contains the trained ranker used during generation.

### 3. Train the VAE

The VAE uses the trees built from `data/train.txt` in step 1. The ranker split does not create or modify `train.txt` or `test.txt`.

```bash
python scripts/train.py --run runs --epochs 50
```

## Generate isomers

```bash
python scripts/generate_isomers.py C12H8Cl2N2O --top-k 10 --samples 2
```

The example writes `runs/C12H8Cl2N2O.csv` with `formula` and `smiles` columns. `--top-k` limits the number of fragment combinations decoded, not the number enumerated. `--samples` sets the number of latent vector pairs sampled per combination.

Only unique, RDKit-readable structures matching the requested elemental counts are written. Generation is stochastic and non-exhaustive. Large formulas may require substantial enumeration time and memory.
