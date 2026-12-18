import pickle
import random

import torch
from torch.utils.data import DataLoader

from ..core.jtmpn import JTMPN
from ..core.jtnn_enc import JTNNEncoder
from ..core.mpn import MPN


def training_batches(folder, vocab, batch_size):
    # Reload each epoch because tree decoding mutates the neighbor lists.
    with (folder / "trees.pkl").open("rb") as f:
        trees = pickle.load(f)
    random.shuffle(trees)
    loader = DataLoader(
        trees,
        batch_size=batch_size,
        drop_last=True,
        collate_fn=lambda batch: tensorize(batch, vocab),
    )
    yield from loader


def tensorize(tree_batch, vocab, assm=True):
    index = 0
    for tree in tree_batch:
        for node in tree.nodes:
            node.idx = index
            node.wid = vocab.get_index(node.smiles)
            index += 1
    fragments = [tree.build_frag_batch() for tree in tree_batch]
    tree_inputs, messages = JTNNEncoder.tensorize(tree_batch)
    graph_inputs = MPN.tensorize([tree.smiles for tree in tree_batch])
    assembly = (None, None)
    if assm:
        candidates, indices = [], []
        for i, tree in enumerate(tree_batch):
            for node in tree.nodes:
                if node.is_leaf or len(node.cands) == 1:
                    continue
                candidates.extend((s, tree.nodes, node) for s in node.cands)
                indices.extend([i] * len(node.cands))
        # All nodes may be leaves or have only one possible attachment.
        holder = JTMPN.tensorize(candidates, messages) if candidates else None
        assembly = (holder, torch.LongTensor(indices))
    return tree_batch, tree_inputs, graph_inputs, assembly, fragments
