from rdkit import Chem


def fix_missing_h_from_smiles(mol, verbose=True):
    # mol = Chem.MolFromSmiles(smiles, sanitize=False)

    if mol is None:
        return None

    mol.UpdatePropertyCache(strict=False)
    rw = Chem.RWMol(mol)

    target_valence = {
        "C": 4,
        "N": 3,
        "O": 2,
    }

    fixed_atoms = []

    for atom in rw.GetAtoms():
        idx = atom.GetIdx()
        symbol = atom.GetSymbol()

        if symbol not in target_valence:
            continue

        if atom.GetFormalCharge() != 0:
            continue

        if atom.GetIsAromatic():
            continue

        atom.UpdatePropertyCache(strict=False)

        current_valence = atom.GetTotalValence()
        target = target_valence[symbol]

        missing_h = target - current_valence

        if missing_h <= 0:
            continue

        old_h = atom.GetNumExplicitHs()
        atom.SetNumExplicitHs(old_h + int(missing_h))
        atom.SetNoImplicit(True)

        fixed_atoms.append(
            {
                "idx": idx,
                "symbol": symbol,
                "old_valence": current_valence,
                "add_H": int(missing_h),
            }
        )

    try:
        fixed = rw.GetMol()
        fixed.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(fixed)

        fixed_smiles = Chem.MolToSmiles(fixed, canonical=True, isomericSmiles=False)

        # if verbose:
        #     for x in fixed_atoms:
        #         print(x)
        #     print(smiles)
        mol = Chem.MolFromSmiles(fixed_smiles)
        return mol

    except Exception as e:
        if verbose:
            print("Repair failed:", e)
        return None


if __name__ == "__main__":
    smiles = "N=N[CH]N[CH]C([N+]([O-])=O)([N+]([O-])=O)[N+]([O-])=O"

    fixed = fix_missing_h_from_smiles(smiles)

    print("final =", fixed)
