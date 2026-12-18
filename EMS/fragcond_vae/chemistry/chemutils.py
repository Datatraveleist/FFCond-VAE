# -*- coding: utf-8 -*-
"""
chemutils.py -- Single-Bond Assembly JT-VAE v7

Purpose
-------
Keep the original JT-VAE training paradigm:
    JTNNEncoder + JTNNDecoder + MPN + JTMPN Assembly
    loss = word_loss + topo_loss + assm_loss + beta * KL

But change the chemical meaning of assembly:
    OLD JT-VAE: fragments are merged through shared atoms/bonds.
    NEW v7    : fragments are kept intact and connected by newly added SINGLE bonds.

Critical v7 fix
---------------
Preprocessing must generate assembly candidates, and the true single-bond
attachment mode must be included in node.cands.  Therefore each MolTreeNode has:
    node.true_amap : [(neighbor_nid, center_local_atom_idx, neighbor_local_atom_idx), ...]
    node.label     : mapped SMILES produced by the true single-bond assembly
    node.cands     : enumerated candidate mapped SMILES including node.label

Fragment decomposition rules
----------------------------
1. Rings are complete fragments.
2. Ring [n+]-[O-] is merged with its ring.
3. Nitro [N+](=O)[O-] is always an independent complete fragment. Its C/N/O
   anchor is never merged into the nitro fragment.
4. Any non-single bond is included in one fragment. If the non-single bond touches
   a ring, it is merged with that ring.
5. Fragment edges are original inter-fragment SINGLE bonds; a spanning tree is used
   for JT-VAE tree training.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import rdkit.Chem as Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers

MST_MAX_WEIGHT = 100
MAX_NCAND = 2000


@dataclass
class FragmentDecompConfig:
    merge_double_bond_with_ring: bool = True
    merge_ring_leaf_fragments: bool = True
    keep_all_fragment_edges: bool = False


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def union_many(self, atoms: Iterable[int]):
        atoms = list(atoms)
        if len(atoms) <= 1:
            return
        root = atoms[0]
        for a in atoms[1:]:
            self.union(root, a)


def set_atommap(mol, num=0):
    if mol is None:
        return
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(num)


def get_mol(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return Chem.MolFromSmiles(smi)


def get_smiles(mol):
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True, kekuleSmiles=True)


def sanitize(mol):
    try:
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        out = Chem.MolFromSmiles(smi)
        return out
    except Exception:
        return None


def copy_atom(atom):
    a = Chem.Atom(atom.GetSymbol())
    a.SetFormalCharge(atom.GetFormalCharge())
    a.SetIsAromatic(atom.GetIsAromatic())
    a.SetIsotope(atom.GetIsotope())
    a.SetAtomMapNum(atom.GetAtomMapNum())
    a.SetChiralTag(atom.GetChiralTag())
    a.SetNoImplicit(atom.GetNoImplicit())
    if atom.GetNumExplicitHs() > 0:
        a.SetNumExplicitHs(atom.GetNumExplicitHs())
    return a


def copy_edit_mol(mol):
    rw = Chem.RWMol(Chem.MolFromSmiles(""))
    for atom in mol.GetAtoms():
        rw.AddAtom(copy_atom(atom))
    for bond in mol.GetBonds():
        rw.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondType())
    return rw


def get_clique_mol(mol, atoms: Sequence[int]):
    frag, _ = get_clique_mol_with_mapping(mol, atoms)
    return frag


def get_clique_mol_with_mapping(mol, atoms: Sequence[int]):
    """Return an H-capped fragment and original-to-local atom mapping.

    RDKit performs the aromatic fragment extraction.  The raw fragment is read
    without sanitization first, because an aromatic cut site such as ``n(-R)``
    is temporarily invalid until the removed R bond is replaced by H.  Every
    original bond crossing the fragment boundary contributes exactly one
    explicit H cap.  Only after capping do we sanitize the fragment.

    Consequently C/[CH3]/[CH2]/[CH] produced only by different numbers of cut
    bonds collapse to the same saturated vocabulary item, while aromatic
    ``n``/``[nH]``, formal charges and energetic functional groups are retained.
    """
    atoms = sorted(set(int(a) for a in atoms))
    if not atoms:
        return None, {}

    old_maps = {}
    for a in atoms:
        atom = mol.GetAtomWithIdx(a)
        old_maps[a] = atom.GetAtomMapNum()
        atom.SetAtomMapNum(a + 1)

    try:
        smi = Chem.MolFragmentToSmiles(
            mol,
            atomsToUse=atoms,
            canonical=True,
            isomericSmiles=True,
            kekuleSmiles=False,
            allHsExplicit=False,
            allBondsExplicit=False,
        )
        # The uncapped aromatic fragment can be temporarily invalid.  Reading
        # with sanitize=False preserves atom maps so the exact cut sites can be
        # capped before aromaticity/valence validation.
        frag = Chem.MolFromSmiles(smi, sanitize=False)
        if frag is None:
            raise ValueError(
                "cannot parse raw RDKit fragment: parent=%s atoms=%s fragment=%s"
                % (Chem.MolToSmiles(mol), atoms, smi)
            )

        orig_to_local = {}
        for atom in frag.GetAtoms():
            amap = atom.GetAtomMapNum()
            if amap > 0:
                orig_to_local[amap - 1] = atom.GetIdx()
        if len(orig_to_local) != len(atoms):
            raise ValueError(
                "incomplete fragment mapping: parent=%s atoms=%s mapped=%s fragment=%s"
                % (
                    Chem.MolToSmiles(mol),
                    atoms,
                    sorted(orig_to_local),
                    smi,
                )
            )

        atom_set = set(atoms)
        rw = Chem.RWMol(frag)

        for orig_idx in atoms:
            local_idx = orig_to_local[orig_idx]
            local_atom = rw.GetAtomWithIdx(local_idx)
            parent_atom = mol.GetAtomWithIdx(orig_idx)

            # tree_decomp creates fragment edges only from original single
            # bonds.  Count every removed external single bond and replace it
            # by one H.  This also converts substituted pyrrolic n(-R) to [nH].
            cut_single_bonds = sum(
                1
                for bond in parent_atom.GetBonds()
                if bond.GetBondType() == Chem.rdchem.BondType.SINGLE
                and bond.GetOtherAtomIdx(orig_idx) not in atom_set
            )

            if cut_single_bonds:
                local_atom.SetNumExplicitHs(local_atom.GetNumExplicitHs() + cut_single_bonds)
                local_atom.SetNumRadicalElectrons(0)
                local_atom.SetNoImplicit(True)

            local_atom.SetAtomMapNum(0)

        frag = rw.GetMol()
        try:
            frag.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(frag)
        except Exception as e:
            raise ValueError(
                "H-capped fragment sanitization failed: "
                "parent=%s atoms=%s raw_fragment=%s normalized_fragment=%s "
                "reason=%s: %s"
                % (
                    Chem.MolToSmiles(mol),
                    atoms,
                    smi,
                    Chem.MolToSmiles(frag, canonical=False),
                    type(e).__name__,
                    e,
                )
            ) from e

        return frag, orig_to_local
    finally:
        for a, old in old_maps.items():
            mol.GetAtomWithIdx(a).SetAtomMapNum(old)


def decode_stereo(smiles2D):
    mol = Chem.MolFromSmiles(smiles2D)
    if mol is None:
        return []
    return [Chem.MolToSmiles(x, isomericSmiles=True) for x in EnumerateStereoisomers(mol)]


def _ring_sets(mol):
    return [set(map(int, r)) for r in mol.GetRingInfo().AtomRings()]


def _make_tree_edges(n_nodes: int, raw_edges: List[Tuple[int, int]]):
    if n_nodes <= 1:
        return []
    seen, dedup = set(), []
    for u, v in raw_edges:
        if u == v:
            continue
        a, b = sorted((int(u), int(v)))
        if (a, b) not in seen:
            seen.add((a, b))
            dedup.append((a, b))
    uf = UnionFind(n_nodes)
    tree = []
    for u, v in dedup:
        if uf.find(u) != uf.find(v):
            uf.union(u, v)
            tree.append((u, v))
    return tree


def tree_decomp(mol, config: Optional[FragmentDecompConfig] = None):
    if config is None:
        config = FragmentDecompConfig()
    if mol is None:
        raise ValueError("tree_decomp got None mol")
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 1:
        return [[0]], []

    uf = UnionFind(n_atoms)
    rings = _ring_sets(mol)
    atom_to_ring_atoms: Dict[int, Set[int]] = defaultdict(set)

    # 1. rings are complete fragments
    for r in rings:
        uf.union_many(r)
        for a in r:
            atom_to_ring_atoms[a].update(r)

    # 2. ring [n+]-[O-] merged with ring
    n_oxide = Chem.MolFromSmarts("[n+:1]-[O-:2]")
    if n_oxide is not None:
        for m in mol.GetSubstructMatches(n_oxide):
            n_idx, o_idx = int(m[0]), int(m[1])
            if atom_to_ring_atoms.get(n_idx):
                uf.union_many(set(atom_to_ring_atoms[n_idx]) | {o_idx})

    # 3. Nitro is always a complete, independent fragment.  In particular, do
    # not merge its external C/N/O anchor into the nitro group.
    nitro = Chem.MolFromSmarts("[N+](=O)[O-]")
    nitro_cores: List[Set[int]] = []
    if nitro is not None:
        for m in mol.GetSubstructMatches(nitro):
            core = set(map(int, m))
            nitro_cores.append(core)
            uf.union_many(core)

    # 4. azide as complete fragment
    for smarts in ("[N-]=[N+]=N", "N=[N+]=[N-]"):
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None:
            for m in mol.GetSubstructMatches(patt):
                uf.union_many(map(int, m))

    # 5. all non-single bonds as complete fragments; merge with ring if touched
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.rdchem.BondType.SINGLE:
            continue
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        atoms = {a1, a2}
        if config.merge_double_bond_with_ring:
            atoms.update(atom_to_ring_atoms.get(a1, set()))
            atoms.update(atom_to_ring_atoms.get(a2, set()))
        uf.union_many(atoms)

    # 6. Merge every leaf fragment directly attached to a ring fragment into
    # that ring.  A ring may have any number of such leaves; all are merged in
    # one pass.  Nitro groups are protected because rule 3 requires each NO2
    # group to remain an independent fragment.
    if config.merge_ring_leaf_fragments:
        root_atoms: Dict[int, Set[int]] = defaultdict(set)
        for atom_idx in range(n_atoms):
            root_atoms[uf.find(atom_idx)].add(atom_idx)

        adjacency: Dict[int, Set[int]] = defaultdict(set)
        for bond in mol.GetBonds():
            if bond.GetBondType() != Chem.rdchem.BondType.SINGLE:
                continue
            left = uf.find(bond.GetBeginAtomIdx())
            right = uf.find(bond.GetEndAtomIdx())
            if left != right:
                adjacency[left].add(right)
                adjacency[right].add(left)

        ring_roots = {
            root
            for root, atoms in root_atoms.items()
            if any(atom_to_ring_atoms.get(atom_idx) for atom_idx in atoms)
        }
        protected_nitro_roots = {uf.find(next(iter(core))) for core in nitro_cores if core}
        leaves_to_merge = []
        for leaf_root, neighbors in adjacency.items():
            if len(neighbors) != 1 or leaf_root in ring_roots:
                continue
            if leaf_root in protected_nitro_roots:
                continue
            ring_root = next(iter(neighbors))
            if ring_root in ring_roots:
                leaves_to_merge.append((ring_root, leaf_root))
        for ring_root, leaf_root in leaves_to_merge:
            uf.union(ring_root, leaf_root)

    comp_to_atoms = defaultdict(list)
    for a in range(n_atoms):
        comp_to_atoms[uf.find(a)].append(a)
    cliques = [sorted(v) for v in comp_to_atoms.values()]
    cliques.sort(key=lambda x: (min(x), len(x)))

    atom_to_clique = {}
    for i, atoms in enumerate(cliques):
        for a in atoms:
            atom_to_clique[a] = i

    raw_edges = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.rdchem.BondType.SINGLE:
            continue
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        c1, c2 = atom_to_clique[a1], atom_to_clique[a2]
        if c1 != c2:
            raw_edges.append((c1, c2))
    edges = (
        raw_edges if config.keep_all_fragment_edges else _make_tree_edges(len(cliques), raw_edges)
    )
    return cliques, edges


# ---------------------------------------------------------------------
# Single-bond assembly candidates for JT-VAE assembly loss.
# ---------------------------------------------------------------------
def _atom_can_attach(atom):
    if atom.GetSymbol() == "H":
        return False
    if atom.GetFormalCharge() < -1 or atom.GetFormalCharge() > 1:
        return False
    # Avoid using nitro oxide / N-oxide anion as an attachment atom.
    if atom.GetSymbol() == "O" and atom.GetFormalCharge() < 0:
        return False
    return True


def _candidate_pairs(mol1, mol2):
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


def _copy_fragment_into(rw, frag_mol, amap):
    """Copy all atoms/bonds of frag_mol into rw if amap is empty."""
    if len(amap) == 0:
        for atom in frag_mol.GetAtoms():
            amap[atom.GetIdx()] = rw.AddAtom(copy_atom(atom))
        for bond in frag_mol.GetBonds():
            a1 = amap[bond.GetBeginAtomIdx()]
            a2 = amap[bond.GetEndAtomIdx()]
            if rw.GetBondBetweenAtoms(a1, a2) is None:
                rw.AddBond(a1, a2, bond.GetBondType())
    return amap


def _release_one_explicit_h(atom):
    """Consume one explicit H cap before adding a fragment-fragment bond.

    Implicit hydrogens require no manual edit: RDKit recomputes them after the
    new bond is added and the molecule is sanitized.
    """
    if atom.GetNumExplicitHs() > 0:
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
        atom.SetNoImplicit(True)


def _assemble_from_amap(center_mol, neighbors, prev_nodes, amap_list):
    rw = copy_edit_mol(center_mol)
    maps = {0: {a.GetIdx(): a.GetIdx() for a in center_mol.GetAtoms()}}
    for node in prev_nodes + neighbors:
        maps[node.nid] = {}
        _copy_fragment_into(rw, node.mol, maps[node.nid])
    for nei_id, ctr_atom, nei_atom in amap_list:
        if nei_id not in maps:
            continue
        if ctr_atom not in maps[0] or nei_atom not in maps[nei_id]:
            continue
        g1 = maps[0][ctr_atom]
        g2 = maps[nei_id][nei_atom]
        if g1 != g2 and rw.GetBondBetweenAtoms(g1, g2) is None:
            _release_one_explicit_h(rw.GetAtomWithIdx(g1))
            _release_one_explicit_h(rw.GetAtomWithIdx(g2))
            rw.AddBond(g1, g2, Chem.rdchem.BondType.SINGLE)
    return rw.GetMol()


def local_attach(ctr_mol, neighbors, prev_nodes, amap_list):
    return _assemble_from_amap(ctr_mol, neighbors, prev_nodes, amap_list)


def enum_attach(ctr_mol, nei_node, amap, singletons):
    """Enumerate one new single-bond attachment to nei_node.

    Return amap candidates as [(nei_nid, center_atom_idx, neighbor_atom_idx), ...].
    No atom is merged; all candidates add a new single bond.
    """
    att_confs = []
    used_neighbor = {nid for nid, _, _ in amap}
    if nei_node.nid in used_neighbor:
        return []
    for a1, a2 in _candidate_pairs(ctr_mol, nei_node.mol):
        att_confs.append(amap + [(nei_node.nid, a1, a2)])
    return att_confs[:MAX_NCAND]


def has_direct_oo_bond(mol):
    if mol is None:
        return False
    for bond in mol.GetBonds():
        if bond.GetBeginAtom().GetAtomicNum() == 8 and bond.GetEndAtom().GetAtomicNum() == 8:
            return True
    return False


def enum_assemble(node, neighbors, prev_nodes=None, prev_amap=None, force_amap=None):
    """Enumerate local single-bond assembly candidates.

    force_amap is the true attachment map from the original molecule.  It is
    always inserted into the final candidate set, so node.label is guaranteed
    to be trainable by assm_loss even if heuristic enumeration misses it.
    """
    if prev_nodes is None:
        prev_nodes = []
    if prev_amap is None:
        prev_amap = []

    all_attach_confs = []
    singletons = [n.nid for n in neighbors + prev_nodes if n.mol.GetNumAtoms() == 1]

    def search(cur_amap, depth):
        if len(all_attach_confs) > MAX_NCAND:
            return
        if depth == len(neighbors):
            all_attach_confs.append(cur_amap)
            return
        nei = neighbors[depth]
        cand_amap = enum_attach(node.mol, nei, cur_amap, singletons)
        cand_smiles, kept = set(), []
        for amap in cand_amap:
            mol = local_attach(node.mol, neighbors[: depth + 1], prev_nodes, amap)
            mol = sanitize(mol)
            if mol is None or has_direct_oo_bond(mol):
                continue
            smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if smi in cand_smiles:
                continue
            cand_smiles.add(smi)
            kept.append(amap)
        for amap in kept:
            search(amap, depth + 1)

    search(prev_amap, 0)

    if force_amap:
        # Insert the true amap first.  This is the key preprocessing fix.
        all_attach_confs.insert(0, list(force_amap))

    candidates, seen, aroma = [], set(), []
    for amap in all_attach_confs:
        mol = local_attach(node.mol, neighbors, prev_nodes, amap)
        mol = sanitize(mol)
        if mol is None or has_direct_oo_bond(mol):
            continue
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if smi in seen:
            continue
        seen.add(smi)
        candidates.append((smi, amap))
        aroma.append(0)
    return candidates, aroma


def attach_mols(ctr_mol, neighbors, prev_nodes, nei_amap):
    raise RuntimeError("attach_mols atom-merge is disabled in single-bond JT-VAE v7")


def attach_single_bond_child(
    cur_mol, parent_node, child_node, parent_atom_idx, child_atom_idx, global_amap
):
    """Attach child after consuming one H cap on each connection atom."""
    if child_node.nid >= len(global_amap):
        raise IndexError("global_amap too short")
    if global_amap[child_node.nid] is None:
        global_amap[child_node.nid] = {}
    _copy_fragment_into(cur_mol, child_node.mol, global_amap[child_node.nid])
    g_parent = global_amap[parent_node.nid][parent_atom_idx]
    g_child = global_amap[child_node.nid][child_atom_idx]
    if cur_mol.GetBondBetweenAtoms(g_parent, g_child) is None:
        _release_one_explicit_h(cur_mol.GetAtomWithIdx(g_parent))
        _release_one_explicit_h(cur_mol.GetAtomWithIdx(g_child))
        cur_mol.AddBond(g_parent, g_child, Chem.rdchem.BondType.SINGLE)
    return cur_mol


def is_special_leaf_fragment(mol):
    if mol is None:
        return False
    smarts_list = ["[N+](=O)[O-]", "[n+]-[O-]", "[N-]=[N+]=N", "N=[N+]=[N-]"]
    for smarts in smarts_list:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            return True
    return False
