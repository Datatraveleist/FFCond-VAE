# -*- coding: utf-8 -*-
import os
import pickle
from multiprocessing import Pool
from optparse import OptionParser
from collections import Counter

import rdkit
from ..core.mol_tree import MolTree


def tensorize(smiles, assm=True):
    mol_tree = MolTree(smiles)
    mol_tree.recover()
    if assm:
        mol_tree.assemble()
        for node in mol_tree.nodes:
            if node.label not in node.cands:
                node.cands.append(node.label)
    mol_tree.frag_smiles = [node.smiles for node in mol_tree.nodes]
    mol_tree.frag_smiles_batch = dict(Counter(mol_tree.frag_smiles))
    mol_tree.frag_wids = None
    mol_tree.frag_batch = None
    if hasattr(mol_tree, "mol"):
        del mol_tree.mol
    for node in mol_tree.nodes:
        if hasattr(node, "mol"):
            del node.mol
    return mol_tree


def _safe_tensorize(smi):
    try:
        return tensorize(smi), None
    except Exception as e:
        return None, f"{smi}\t{type(e).__name__}: {e}"


if __name__ == "__main__":
    lg = rdkit.RDLogger.logger()
    lg.setLevel(rdkit.RDLogger.CRITICAL)
    parser = OptionParser()
    parser.add_option("-t", "--train", dest="train_path", default="train.txt")
    parser.add_option("-n", "--split", dest="nsplits", default=1)
    parser.add_option("-j", "--jobs", dest="njobs", default=1)
    parser.add_option("-o", "--out_dir", dest="out_dir", default="train")
    opts, args = parser.parse_args()
    opts.njobs = int(opts.njobs)
    num_splits = int(opts.nsplits)
    if opts.njobs < 1 or num_splits < 1:
        parser.error("--jobs and --split must be positive")
    os.makedirs(opts.out_dir, exist_ok=True)

    smiles = []
    with open(opts.train_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip().split()[0] if line.strip() else ""
            if s:
                smiles.append(s)

    if opts.njobs > 1:
        with Pool(opts.njobs) as pool:
            results = pool.map(_safe_tensorize, smiles)
    else:
        results = [_safe_tensorize(s) for s in smiles]

    all_data, failed = [], []
    for obj, err in results:
        if obj is not None:
            all_data.append(obj)
        if err is not None:
            failed.append(err)

    shard_size = max(1, (len(all_data) + num_splits - 1) // num_splits)
    # A prior run with more shards would silently contribute stale training data.
    shard_count = (len(all_data) + shard_size - 1) // shard_size
    expected = {f"tensors-{i}.pkl" for i in range(shard_count)}
    stale = {name for name in os.listdir(opts.out_dir) if name.endswith(".pkl")} - expected
    if stale:
        raise SystemExit(f"Unexpected pickle files in {opts.out_dir}. Use a fresh --out_dir.")
    for split_id in range(shard_count):
        start = split_id * shard_size
        sub = all_data[start : start + shard_size]
        with open(os.path.join(opts.out_dir, f"tensors-{split_id}.pkl"), "wb") as f:
            pickle.dump(sub, f, pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(opts.out_dir, "preprocess_failed.txt"), "w", encoding="utf-8") as f:
        for x in failed:
            f.write(x + "\n")
    print("total =", len(smiles))
    print("ok =", len(all_data), "rate = %.4f" % (len(all_data) / max(1, len(smiles))))
    print("failed =", len(failed))
    print("saved to:", opts.out_dir)
    if not all_data:
        raise SystemExit("No valid training trees. Check the input and preprocess_failed.txt.")
