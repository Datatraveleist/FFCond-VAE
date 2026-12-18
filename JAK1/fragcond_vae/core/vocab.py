from rdkit import Chem


def normalize_fragment_smiles(smiles):
    """Use identical canonical Kekule SMILES for vocabulary and tree nodes."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f"Invalid fragment SMILES: {smiles}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True, kekuleSmiles=True)


class Vocab:
    def __init__(self, smiles_list):
        self.vocab = list(dict.fromkeys(map(normalize_fragment_smiles, smiles_list)))
        self.vmap = {s: i for i, s in enumerate(self.vocab)}

    def get_index(self, smiles):
        normalized = normalize_fragment_smiles(smiles)
        if normalized not in self.vmap:
            raise KeyError(
                "Fragment not found in vocab: "
                f"raw={smiles!r}, normalized={normalized!r}, vocab_size={len(self.vocab)}"
            )
        return self.vmap[normalized]

    def get_smiles(self, idx):
        return self.vocab[idx]

    def size(self):
        return len(self.vocab)
