# FFCond-VAE

FFCond-VAE is a formula- and fragment-conditioned variational autoencoder for generating candidate molecular isomers. A fragment ranker selects combinations compatible with a molecular formula, and a junction-tree VAE predicts how to connect them.

![FFCond-VAE workflow: formula and fragment selection and isomer generation](TOC.png)

This repository contains **two separately trained variants**. The table gives vocabulary sizes from the original study.

| Variant                | Source structures | Archived vocabulary | Release contents        |
| ---------------------- | ----------------: | ------------------: | ----------------------- |
| [JAK1](JAK1/README.md) |               615 |                 174 | Training and generation |
| [EMS](EMS/README.md)   |             1,499 |                 493 | Training and generation |

The original variants differ in fragmentation, candidate ranking, tree decoding and connection checks. Fragment IDs are local to each vocabulary.

## How fragment ranking works

The [JAK1](JAK1/fragcond_vae/generation/fragment_ranker_pipeline.py) and [EMS](EMS/fragcond_vae/generation/fragment_ranker_pipeline.py) versions of `fragment_ranker_pipeline.py` train a LightGBM LambdaRank model to rank fragment combinations for a given molecular formula. The ranker and VAE are trained separately. During generation, the ranker selects candidate combinations, and the VAE predicts how to connect their fragments.

The ranker automatically splits the data by molecular formula. This split is independent of the VAE training set in `data/train.txt`.

## Environment

Both variants use the `VNGNN` Conda environment. From the repository root, create it once and activate it:

```bash
conda env create -f environment.yml
conda activate VNGNN
```

If `VNGNN` is already installed, run only `conda activate VNGNN`.

| Dependency | Version |
| --- | --- |
| Python | 3.11.14 |
| RDKit | 2026.3.3 |
| PyTorch | 2.7.1 |
| NumPy | 2.4.6 |
| SciPy | 1.16.3 |
| scikit-learn | 1.9.0 |
| LightGBM | 4.7.0 |
| joblib | 1.5.3 |

Choose one variant below and start from the repository root.

## Run JAK1

```bash
cd JAK1
```

Follow the [JAK1 instructions](JAK1/README.md) from that directory.

## Run EMS

```bash
cd EMS
```

Follow the [EMS instructions](EMS/README.md) from that directory.

## Acknowledgments

This model is based on [jtvae](https://github.com/kamikaze0923/jtvae) with custom modifications. We thank the jtvae authors for making their code publicly available.

