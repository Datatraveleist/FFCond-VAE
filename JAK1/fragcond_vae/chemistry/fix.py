from rdkit import Chem


def fix_missing_h_from_smiles(mol):
    """Restore missing hydrogens on neutral nonaromatic atoms after assembly."""
    if mol is None:
        return None
    mol.UpdatePropertyCache(strict=False)
    rw = Chem.RWMol(mol)
    targets = {"C": 4, "N": 3, "O": 2}
    for atom in rw.GetAtoms():
        target = targets.get(atom.GetSymbol())
        if target is None or atom.GetFormalCharge() or atom.GetIsAromatic():
            continue
        atom.UpdatePropertyCache(strict=False)
        missing = target - atom.GetTotalValence()
        if missing > 0:
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + int(missing))
            atom.SetNoImplicit(True)
    try:
        fixed = rw.GetMol()
        fixed.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(fixed)
        # Preserve the original non-isomeric round trip.
        return Chem.MolFromSmiles(Chem.MolToSmiles(fixed, canonical=True, isomericSmiles=False))
    except (ValueError, RuntimeError):
        return None
