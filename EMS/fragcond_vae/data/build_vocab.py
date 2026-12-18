# -*- coding: utf-8 -*-
"""Build a JAK1-style hydrogen-capped vocabulary using EMS fragmentation rules.

``MolTree`` extracts fragments. Hydrogen caps replace broken bonds before indexing,
so variants differing only in external bonds (C, CH3, CH2) share a saturated form (C).
"""

import argparse
import json
from collections import Counter

import rdkit
from rdkit import Chem

from ..core.mol_tree import MolTree


def read_smiles(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.append(line.split()[0])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", default="data.txt")
    parser.add_argument("-o", "--output", default="vocab.txt")
    parser.add_argument("--smiles2frags", default="smiles2frags.json")
    parser.add_argument("--frag_count", default="fragment_count.tsv")
    parser.add_argument("--failed", default="build_vocab_failed.txt")
    parser.add_argument("--min_freq", type=int, default=1)
    args = parser.parse_args()

    lg = rdkit.RDLogger.logger()
    lg.setLevel(rdkit.RDLogger.CRITICAL)

    smiles_list = read_smiles(args.input)
    counter = Counter()
    smiles2frags = {}
    failed = []

    for smi in smiles_list:
        try:
            tree = MolTree(smi)
            frags = [node.smiles for node in tree.nodes]
            smiles2frags[smi] = frags
            counter.update(frags)
        except Exception as e:
            failed.append("%s\t%s" % (smi, repr(e)))

    vocab = [frag for frag, cnt in counter.items() if cnt >= args.min_freq]

    def sort_key(s):
        mol = Chem.MolFromSmiles(s)
        n_atom = mol.GetNumAtoms() if mol is not None else 0
        return (-n_atom, -counter[s], s)

    vocab = sorted(vocab, key=sort_key)

    with open(args.output, "w", encoding="utf-8") as f:
        for x in vocab:
            f.write(x + "\n")

    with open(args.smiles2frags, "w", encoding="utf-8") as f:
        json.dump(smiles2frags, f, indent=2, ensure_ascii=False)

    with open(args.frag_count, "w", encoding="utf-8") as f:
        f.write("fragment\tcount\n")
        for frag, cnt in counter.most_common():
            f.write("%s\t%d\n" % (frag, cnt))

    with open(args.failed, "w", encoding="utf-8") as f:
        for line in failed:
            f.write(line + "\n")

    print("Input molecules:", len(smiles_list))
    print("Successfully fragmented:", len(smiles2frags))
    print("Failures:", len(failed))
    print("Vocabulary size after hydrogen capping:", len(vocab))
    print("Saved to:", args.output)


if __name__ == "__main__":
    main()
