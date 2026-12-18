import torch
from torch.utils.data import Dataset, DataLoader
from ..core.jtnn_enc import JTNNEncoder
from ..core.mpn import MPN
from ..core.jtmpn import JTMPN
import pickle
import os
import random


def _pickle_files(folder):
    # Preprocessing also writes a plain-text failure report in this directory.
    with os.scandir(folder) as entries:
        files = sorted(e.name for e in entries if e.name.endswith(".pkl") and e.is_file())
    if not files:
        raise FileNotFoundError(f"No preprocessed .pkl files found in {folder}")
    return files


class PairTreeFolder(object):
    def __init__(
        self,
        data_folder,
        vocab,
        batch_size,
        num_workers=4,
        shuffle=True,
        y_assm=True,
        replicate=None,
    ):
        self.data_folder = data_folder
        self.data_files = _pickle_files(data_folder)
        self.batch_size = batch_size
        self.vocab = vocab
        self.num_workers = num_workers
        self.y_assm = y_assm
        self.shuffle = shuffle

        if replicate is not None:  # expand is int
            self.data_files = self.data_files * replicate

    def __iter__(self):
        for fn in self.data_files:
            fn = os.path.join(self.data_folder, fn)
            with open(fn, "rb") as f:
                data = pickle.load(f)

            if self.shuffle:
                random.shuffle(data)  # shuffle data before batch

            batches = [data[i : i + self.batch_size] for i in range(0, len(data), self.batch_size)]
            if batches and len(batches[-1]) < self.batch_size:
                batches.pop()

            dataset = PairTreeDataset(batches, self.vocab, self.y_assm)
            dataloader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=lambda x: x[0],
            )

            for b in dataloader:
                yield b

            del data, batches, dataset, dataloader


class MolTreeFolder(object):
    def __init__(
        self, data_folder, vocab, batch_size, num_workers=4, shuffle=True, assm=True, replicate=None
    ):
        self.data_folder = data_folder
        self.data_files = _pickle_files(data_folder)
        self.batch_size = batch_size
        self.vocab = vocab
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.assm = assm

        if replicate is not None:  # expand is int
            self.data_files = self.data_files * replicate

    def __iter__(self):
        for fn in self.data_files:
            fn = os.path.join(self.data_folder, fn)
            with open(fn, "rb") as f:
                data = pickle.load(f)

            if self.shuffle:
                random.shuffle(data)  # shuffle data before batch

            batches = [data[i : i + self.batch_size] for i in range(0, len(data), self.batch_size)]
            if batches and len(batches[-1]) < self.batch_size:
                batches.pop()

            dataset = MolTreeDataset(batches, self.vocab, self.assm)
            dataloader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=lambda x: x[0],
            )

            for b in dataloader:
                yield b

            del data, batches, dataset, dataloader


class PairTreeDataset(Dataset):
    def __init__(self, data, vocab, y_assm):
        self.data = data
        self.vocab = vocab
        self.y_assm = y_assm

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        batch0, batch1 = zip(*self.data[idx])
        return tensorize(batch0, self.vocab, assm=False), tensorize(
            batch1, self.vocab, assm=self.y_assm
        )


class MolTreeDataset(Dataset):
    def __init__(self, data, vocab, assm=True):
        self.data = data
        self.vocab = vocab
        self.assm = assm

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Return the tensorized batch.
        The batch-level tensorize(...) function must return:
            (
                mol_batch,
                jtenc_holder,
                mpn_holder,
                jtmpn_holder,
                frag_batch
            )
        Here frag_batch is:
            [ {wid: count, ...}, {wid: count, ...}, ... ]
        """
        batch_data = self.data[idx]
        batch = tensorize(batch_data, self.vocab, assm=self.assm)
        return batch


def tensorize(tree_batch, vocab, assm=True):
    set_batch_nodeID(tree_batch, vocab)

    frag_batch = []
    for mol_tree in tree_batch:
        mol_tree.build_frag_batch()
        frag_batch.append(mol_tree.frag_batch)

    smiles_batch = [tree.smiles for tree in tree_batch]
    jtenc_holder, mess_dict = JTNNEncoder.tensorize(tree_batch)
    mpn_holder = MPN.tensorize(smiles_batch)

    if assm is False:
        jtmpn_holder = None
        batch_idx = None
        return tree_batch, jtenc_holder, mpn_holder, (jtmpn_holder, batch_idx), frag_batch

    cands = []
    batch_idx = []
    for i, mol_tree in enumerate(tree_batch):
        for node in mol_tree.nodes:
            if node.is_leaf or len(node.cands) == 1:
                continue
            cands.extend([(cand, mol_tree.nodes, node) for cand in node.cands])
            batch_idx.extend([i] * len(node.cands))

    # Some batches may contain no assembly training targets.
    # This is normal when all nodes are leaves or each node has only one candidate.
    # Do not call JTMPN.tensorize([]), because torch.stack([]) will fail.
    if len(cands) == 0:
        jtmpn_holder = None
        batch_idx = torch.LongTensor([])
    else:
        jtmpn_holder = JTMPN.tensorize(cands, mess_dict)
        batch_idx = torch.LongTensor(batch_idx)

    return tree_batch, jtenc_holder, mpn_holder, (jtmpn_holder, batch_idx), frag_batch


def set_batch_nodeID(mol_batch, vocab):
    tot = 0
    for mol_tree in mol_batch:
        for node in mol_tree.nodes:
            node.idx = tot
            node.wid = vocab.get_index(node.smiles)
            tot += 1
