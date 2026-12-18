"""Serialize JAK1 training trees using the previously built fragment vocabulary."""

import argparse
import pickle
from pathlib import Path

from rdkit import RDLogger

from ..core.mol_tree import MolTree
from ..core.vocab import Vocab


def training_tree(smiles, vocab):
    tree = MolTree(smiles)
    tree.recover()
    tree.assemble()
    del tree.mol
    for node in tree.nodes:
        vocab.get_index(node.smiles)
        if node.label not in node.cands:
            node.cands.append(node.label)
        del node.mol
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-t", "--train", type=Path, default=Path("data/train.txt"))
    parser.add_argument("--vocab", type=Path, default=Path("runs/vocab.txt"))
    parser.add_argument("-o", "--out_dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    vocab = Vocab(args.vocab.read_text(encoding="utf-8").split())
    train = args.train.read_text(encoding="utf-8").split()
    trees = [training_tree(s, vocab) for s in train]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "trees.pkl").open("wb") as f:
        pickle.dump(trees, f, pickle.HIGHEST_PROTOCOL)
    print(f"{len(trees)} training trees")


if __name__ == "__main__":
    main()
