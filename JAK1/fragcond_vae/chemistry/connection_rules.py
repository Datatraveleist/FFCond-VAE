"""JAK1 fragment attachment and bond checks."""


def _atom_can_attach(atom):
    if atom.GetSymbol() == "H":
        return False
    if atom.GetFormalCharge() < -1 or atom.GetFormalCharge() > 1:
        return False
    # Avoid using nitro oxide / N-oxide anion as an attachment atom.
    if atom.GetSymbol() == "O" and atom.GetFormalCharge() < 0:
        return False
    return True


def candidate_pairs(mol1, mol2):
    pairs = []
    for a1 in mol1.GetAtoms():
        if not _atom_can_attach(a1):
            continue
        for a2 in mol2.GetAtoms():
            if not _atom_can_attach(a2):
                continue
            if a1.GetAtomicNum() == 8 and a2.GetAtomicNum() == 8:
                continue
            pairs.append((a1.GetIdx(), a2.GetIdx()))
    return pairs


def has_direct_oo_bond(mol):
    if mol is None:
        return False
    for bond in mol.GetBonds():
        if bond.GetBeginAtom().GetAtomicNum() == 8 and bond.GetEndAtom().GetAtomicNum() == 8:
            return True
    return False
