# -*- coding: utf-8 -*-
"""
connection_rules.py

Shared checks for fragment connections and candidate energetic molecules.

Overview
--------
1. Check sanitization, connectivity, charge, radicals and valence.
2. Check consecutive non-ring nitrogen atoms.
3. Check O-O, N-O-N and unusual C-O-N linkages.
4. Validate nitro, nitrate ester, nitramine, azide, carbonyl and N-oxide groups.
5. Count nitro groups attached to each carbon.
6. Check newly formed three- and four-membered rings rich in N or O.
7. Apply soft penalties to rare structures and sensitive linkages.
8. Identify permitted attachment atoms and check their compatibility.

Dependencies
----
pip install rdkit

Scope
----
These rules primarily cover neutral CHNO energetic molecules.
Salts, ionic liquids, perchlorates and metal-containing systems need additional rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rdkit import Chem
from rdkit.Chem import rdchem


class Severity(str, Enum):
    HARD = "hard"
    WHITELIST = "whitelist"
    SOFT = "soft"


@dataclass
class RuleMessage:
    rule_id: str
    severity: Severity
    message: str
    atom_indices: Tuple[int, ...] = ()
    penalty: float = 0.0


@dataclass
class ValidationResult:
    smiles: Optional[str]
    valid: bool
    hard_violations: List[RuleMessage] = field(default_factory=list)
    whitelist_hits: List[RuleMessage] = field(default_factory=list)
    soft_warnings: List[RuleMessage] = field(default_factory=list)
    total_penalty: float = 0.0

    def add(self, item: RuleMessage) -> None:
        if item.severity == Severity.HARD:
            self.hard_violations.append(item)
        elif item.severity == Severity.WHITELIST:
            self.whitelist_hits.append(item)
        else:
            self.soft_warnings.append(item)
            self.total_penalty += item.penalty

    def finalize(self) -> "ValidationResult":
        self.valid = len(self.hard_violations) == 0
        return self

    def to_dict(self) -> Dict:
        return {
            "smiles": self.smiles,
            "valid": self.valid,
            "total_penalty": self.total_penalty,
            "hard_violations": [
                {
                    "rule_id": x.rule_id,
                    "message": x.message,
                    "atom_indices": list(x.atom_indices),
                }
                for x in self.hard_violations
            ],
            "whitelist_hits": [
                {
                    "rule_id": x.rule_id,
                    "message": x.message,
                    "atom_indices": list(x.atom_indices),
                }
                for x in self.whitelist_hits
            ],
            "soft_warnings": [
                {
                    "rule_id": x.rule_id,
                    "message": x.message,
                    "atom_indices": list(x.atom_indices),
                    "penalty": x.penalty,
                }
                for x in self.soft_warnings
            ],
        }


@dataclass
class RuleConfig:
    """
    Rule switches and thresholds.

    allow_peroxide:
        False: reject O-O bonds outside the allowlist.
        True: retain O-O bonds with a soft penalty.

    allow_rare_con:
        Allow C-O-N linkages other than nitrate esters.
        Keep this off by default except for intact fragments on the allowlist.

    allow_nonring_n4_whitelist:
        Allow specific conjugated N-N=N-N motifs.

    require_neutral:
        Require a net formal charge of zero.

    max_nonring_n_path:
        Maximum number of consecutive non-ring N atoms in normal mode.
    """

    allow_peroxide: bool = False
    allow_rare_con: bool = False
    allow_nonring_n4_whitelist: bool = True
    require_neutral: bool = True
    max_nonring_n_path: int = 3
    reject_small_heterorings: bool = True
    soft_penalty_multiple_nn: float = 1.0
    soft_penalty_multiple_azide: float = 2.0
    soft_penalty_peroxide: float = 4.0
    soft_penalty_flexible_bridge: float = 0.5
    soft_penalty_crowded_nitro: float = 1.5


SMARTS = {
    "nitro": Chem.MolFromSmarts("[!#8]-[N+](=O)[O-]"),
    "c_nitro": Chem.MolFromSmarts("[#6]-[N+](=O)[O-]"),
    "n_nitro": Chem.MolFromSmarts("[#7]-[N+](=O)[O-]"),
    "nitrate_ester": Chem.MolFromSmarts("[#6]-[O]-[N+](=O)[O-]"),
    "azide": Chem.MolFromSmarts("[!#7]-[N]=[N+]=[N-]"),
    "azo": Chem.MolFromSmarts("[!#1]-[N]=[N]-[!#1]"),
    "peroxide": Chem.MolFromSmarts("[O;X2]-[O;X2]"),
    # N-O-N
    "nonring_n_o_n": Chem.MolFromSmarts("[N;!R]-[O;!R]-[N;!R]"),
    "carbonyl": Chem.MolFromSmarts("[C,c]=[O]"),
    "n_oxide": Chem.MolFromSmarts("[n,N+]-[O-]"),
    "trinitro_carbon": Chem.MolFromSmarts("[C;X4]([N+](=O)[O-])([N+](=O)[O-])([N+](=O)[O-])"),
    "tetranitro_carbon": Chem.MolFromSmarts(
        "[C;X4]([N+](=O)[O-])([N+](=O)[O-])([N+](=O)[O-])([N+](=O)[O-])"
    ),
}


def safe_mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    """Parse and sanitize a SMILES string safely."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
    except Exception:
        return None

    return mol


def canonical_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def formal_charge(mol: Chem.Mol) -> int:
    return sum(atom.GetFormalCharge() for atom in mol.GetAtoms())


def radical_electron_count(mol: Chem.Mol) -> int:
    return sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())


def heavy_atom_components(mol: Chem.Mol) -> int:
    """Return the number of connected components."""
    return len(Chem.GetMolFrags(mol))


def is_single_bond(bond: rdchem.Bond) -> bool:
    return bond.GetBondType() == rdchem.BondType.SINGLE


def is_double_bond(bond: rdchem.Bond) -> bool:
    return bond.GetBondType() == rdchem.BondType.DOUBLE


def atom_symbol(atom: rdchem.Atom) -> str:
    return atom.GetSymbol()


def heavy_neighbors(atom: rdchem.Atom) -> List[rdchem.Atom]:
    return [x for x in atom.GetNeighbors() if x.GetAtomicNum() > 1]


def bond_between(mol: Chem.Mol, i: int, j: int) -> Optional[rdchem.Bond]:
    return mol.GetBondBetweenAtoms(i, j)


def is_carbonyl_carbon(atom: rdchem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False

    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() == 8 and is_double_bond(bond):
            return True
    return False


def is_nitro_n(atom: rdchem.Atom) -> bool:
    """Check whether the atom is the central N of a nitro group."""
    if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 1:
        return False

    oxygen_neighbors = []
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() == 8:
            oxygen_neighbors.append((other, bond))

    if len(oxygen_neighbors) != 2:
        return False

    has_double_o = any(is_double_bond(bond) for _, bond in oxygen_neighbors)
    has_negative_o = any(o.GetFormalCharge() == -1 for o, _ in oxygen_neighbors)
    return has_double_o and has_negative_o


def is_nitro_oxygen(atom: rdchem.Atom) -> bool:
    if atom.GetAtomicNum() != 8:
        return False
    return any(is_nitro_n(nbr) for nbr in atom.GetNeighbors())


def is_carbonyl_oxygen(atom: rdchem.Atom) -> bool:
    if atom.GetAtomicNum() != 8:
        return False

    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() == 6 and is_double_bond(bond):
            return True
    return False


def is_n_oxide_external_oxygen(atom: rdchem.Atom) -> bool:
    if atom.GetAtomicNum() != 8 or atom.GetFormalCharge() != -1:
        return False

    for nbr in atom.GetNeighbors():
        if nbr.GetAtomicNum() == 7 and nbr.GetFormalCharge() > 0:
            return True
    return False


def is_azide_atom(atom: rdchem.Atom) -> bool:
    """Check whether the nitrogen belongs to an azide."""
    if atom.GetAtomicNum() != 7:
        return False

    mol = atom.GetOwningMol()
    idx = atom.GetIdx()
    for match in mol.GetSubstructMatches(SMARTS["azide"]):
        if idx in match:
            return True
    return False


def is_azide_terminal_connection_n(atom: rdchem.Atom) -> bool:
    """
    Check for the neutral terminal N connecting an azide to the scaffold.
    SMARTS match order: [external atom, terminal N, central N+, terminal N-].
    """
    if atom.GetAtomicNum() != 7:
        return False

    mol = atom.GetOwningMol()
    idx = atom.GetIdx()
    for match in mol.GetSubstructMatches(SMARTS["azide"]):
        if idx == match[1]:
            return True
    return False


def is_allowed_attachment_atom(atom: rdchem.Atom) -> bool:
    """
    Screen candidate attachment sites.

    Allowed:
    - Carbon with available valence;
    - Ordinary neutral nitrogen;
    - Neutral bridging oxygen in a nitrate ester;
    - Ether or ester oxygen, subject to attachment role checks.

    Excluded:
    - Nitro oxygen;
    - Carbonyl oxygen;
    - Exocyclic N-oxide oxygen;
    - Central or negatively charged terminal azide nitrogen;
    - Saturated atoms with no available valence.
    """
    if is_nitro_oxygen(atom):
        return False

    if is_carbonyl_oxygen(atom):
        return False

    if is_n_oxide_external_oxygen(atom):
        return False

    if is_azide_atom(atom) and not is_azide_terminal_connection_n(atom):
        return False

    if atom.GetNumRadicalElectrons() > 0:
        return False

    if atom.GetAtomicNum() not in {6, 7, 8}:
        return False

    try:
        if atom.GetImplicitValence() <= 0 and atom.GetNumExplicitHs() == 0:
            return False
    except Exception:
        pass

    return True


class OxygenType(str, Enum):
    NITRO_O = "nitro_oxygen"
    CARBONYL_O = "carbonyl_oxygen"
    N_OXIDE_O = "n_oxide_external_oxygen"
    NITRATE_O = "nitrate_ester_bridge_oxygen"
    PEROXIDE_O = "peroxide_oxygen"
    ESTER_O = "ester_or_carbonate_oxygen"
    ETHER_O = "ether_oxygen"
    RING_O = "ring_oxygen"
    HYDROXY_O = "hydroxy_oxygen"
    SPECIAL_C_O_N = "special_c_o_n_oxygen"
    OTHER = "other_oxygen"


def classify_oxygen(atom: rdchem.Atom) -> OxygenType:
    if atom.GetAtomicNum() != 8:
        raise ValueError("classify_oxygen requires an oxygen atom.")

    if is_nitro_oxygen(atom):
        return OxygenType.NITRO_O

    if is_carbonyl_oxygen(atom):
        return OxygenType.CARBONYL_O

    if is_n_oxide_external_oxygen(atom):
        return OxygenType.N_OXIDE_O

    if atom.IsInRing():
        return OxygenType.RING_O

    neighbors = heavy_neighbors(atom)
    neighbor_nums = [x.GetAtomicNum() for x in neighbors]

    if any(n.GetAtomicNum() == 8 for n in neighbors):
        return OxygenType.PEROXIDE_O

    # C-O-NO2
    if len(neighbors) == 2:
        has_c = any(n.GetAtomicNum() == 6 for n in neighbors)
        nitro_ns = [n for n in neighbors if is_nitro_n(n)]
        if has_c and nitro_ns:
            return OxygenType.NITRATE_O

    if len(neighbors) == 2 and neighbor_nums.count(6) == 2:
        if any(is_carbonyl_carbon(n) for n in neighbors):
            return OxygenType.ESTER_O
        return OxygenType.ETHER_O

    if len(neighbors) == 2 and set(neighbor_nums) == {6, 7}:
        return OxygenType.SPECIAL_C_O_N

    if len(neighbors) == 1 and atom.GetTotalNumHs() > 0:
        return OxygenType.HYDROXY_O

    return OxygenType.OTHER


def nonring_n_graph(mol: Chem.Mol) -> Dict[int, Set[int]]:
    """
    Build an undirected graph of non-ring N atoms.
    Include a bond only if both endpoints and the bond itself are outside rings.
    """
    graph: Dict[int, Set[int]] = {}

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 7 and not atom.IsInRing():
            graph[atom.GetIdx()] = set()

    for bond in mol.GetBonds():
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()

        if bond.IsInRing():
            continue

        if (
            a.GetIdx() in graph
            and b.GetIdx() in graph
            and a.GetAtomicNum() == 7
            and b.GetAtomicNum() == 7
        ):
            graph[a.GetIdx()].add(b.GetIdx())
            graph[b.GetIdx()].add(a.GetIdx())

    return graph


def longest_simple_path_in_small_graph(graph: Dict[int, Set[int]]) -> List[int]:
    """
    Find the longest simple path in a small nitrogen subgraph.

    Non-ring nitrogen chains are typically short enough for depth-first search.
    """
    best: List[int] = []

    def dfs(node: int, path: List[int], visited: Set[int]) -> None:
        nonlocal best

        if len(path) > len(best):
            best = path.copy()

        for nxt in graph.get(node, set()):
            if nxt not in visited:
                visited.add(nxt)
                path.append(nxt)
                dfs(nxt, path, visited)
                path.pop()
                visited.remove(nxt)

    for start in graph:
        dfs(start, [start], {start})

    return best


def is_whitelisted_conjugated_n4(mol: Chem.Mol, path: Sequence[int]) -> bool:
    """
    Allowlisted motif: a conjugated non-ring N-N=N-N bridge.

    Conservative criteria:
    - Exactly four atoms in the path;
    - A central double bond;
    - Single bonds on both sides;
    - No additional nitrogen branches on any of the four atoms;
    - Each terminal nitrogen is bonded to a ring atom.
    """
    if len(path) != 4:
        return False

    bonds = [bond_between(mol, path[i], path[i + 1]) for i in range(3)]
    if any(b is None for b in bonds):
        return False

    if not is_single_bond(bonds[0]):
        return False
    if not is_double_bond(bonds[1]):
        return False
    if not is_single_bond(bonds[2]):
        return False

    for idx in path:
        atom = mol.GetAtomWithIdx(idx)
        n_neighbors = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 7]
        if len(n_neighbors) > 2:
            return False

    left = mol.GetAtomWithIdx(path[0])
    right = mol.GetAtomWithIdx(path[-1])

    left_ring_neighbors = [
        n for n in left.GetNeighbors() if n.GetIdx() not in path and n.IsInRing()
    ]
    right_ring_neighbors = [
        n for n in right.GetNeighbors() if n.GetIdx() not in path and n.IsInRing()
    ]

    return bool(left_ring_neighbors and right_ring_neighbors)


def find_nitro_centers(mol: Chem.Mol) -> Set[int]:
    centers: Set[int] = set()
    for atom in mol.GetAtoms():
        if is_nitro_n(atom):
            centers.add(atom.GetIdx())
    return centers


def count_azide_groups(mol: Chem.Mol) -> int:
    return len(mol.GetSubstructMatches(SMARTS["azide"]))


def count_peroxide_bonds(mol: Chem.Mol) -> int:
    return len(mol.GetSubstructMatches(SMARTS["peroxide"]))


def count_nonring_nn_single_bonds(mol: Chem.Mol) -> int:
    count = 0
    for bond in mol.GetBonds():
        if bond.IsInRing() or not is_single_bond(bond):
            continue

        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        if a.GetAtomicNum() == 7 and b.GetAtomicNum() == 7:
            count += 1
    return count


def nitro_count_on_carbon(atom: rdchem.Atom) -> int:
    if atom.GetAtomicNum() != 6:
        return 0
    return sum(1 for n in atom.GetNeighbors() if is_nitro_n(n))


def is_valid_trinitro_carbon(atom: rdchem.Atom) -> bool:
    """
    Conditions for accepting a carbon with three nitro groups:
    - Neutral carbon;
    - Non-aromatic;
    - sp3;
    - Three nitro nitrogen neighbors;
    - Four heavy-atom neighbors in total;
    - Exactly one non-nitro scaffold connection;
    - Outside any ring.
    """
    if atom.GetAtomicNum() != 6:
        return False
    if atom.GetFormalCharge() != 0:
        return False
    if atom.GetIsAromatic() or atom.IsInRing():
        return False
    if atom.GetHybridization() != rdchem.HybridizationType.SP3:
        return False
    if nitro_count_on_carbon(atom) != 3:
        return False

    neighbors = heavy_neighbors(atom)
    non_nitro_neighbors = [n for n in neighbors if not is_nitro_n(n)]

    return len(neighbors) == 4 and len(non_nitro_neighbors) == 1


def is_nitrate_ester_c_o_n(
    carbon: rdchem.Atom,
    oxygen: rdchem.Atom,
    nitrogen: rdchem.Atom,
) -> bool:
    if carbon.GetAtomicNum() != 6:
        return False
    if oxygen.GetAtomicNum() != 8:
        return False
    if not is_nitro_n(nitrogen):
        return False

    mol = carbon.GetOwningMol()
    b1 = mol.GetBondBetweenAtoms(carbon.GetIdx(), oxygen.GetIdx())
    b2 = mol.GetBondBetweenAtoms(oxygen.GetIdx(), nitrogen.GetIdx())

    return b1 is not None and b2 is not None and is_single_bond(b1) and is_single_bond(b2)


def find_special_c_o_n_paths(mol: Chem.Mol) -> List[Tuple[int, int, int]]:
    """
    Find non-ring C-O-N paths excluding valid C-O-NO2 nitrate esters.
    """
    hits = []

    for oxygen in mol.GetAtoms():
        if oxygen.GetAtomicNum() != 8 or oxygen.IsInRing():
            continue

        neighbors = heavy_neighbors(oxygen)
        if len(neighbors) != 2:
            continue

        carbons = [x for x in neighbors if x.GetAtomicNum() == 6]
        nitrogens = [x for x in neighbors if x.GetAtomicNum() == 7]

        if len(carbons) == 1 and len(nitrogens) == 1:
            c = carbons[0]
            n = nitrogens[0]
            if not is_nitrate_ester_c_o_n(c, oxygen, n):
                hits.append((c.GetIdx(), oxygen.GetIdx(), n.GetIdx()))

    return hits


def find_nonring_n_o_n_paths(mol: Chem.Mol) -> List[Tuple[int, int, int]]:
    hits = []

    for oxygen in mol.GetAtoms():
        if oxygen.GetAtomicNum() != 8 or oxygen.IsInRing():
            continue

        neighbors = heavy_neighbors(oxygen)
        if len(neighbors) != 2:
            continue

        if all(x.GetAtomicNum() == 7 and not x.IsInRing() for x in neighbors):
            hits.append((neighbors[0].GetIdx(), oxygen.GetIdx(), neighbors[1].GetIdx()))

    return hits


def find_small_heterorings(mol: Chem.Mol) -> List[Tuple[int, ...]]:
    """
    Check three- and four-membered rings containing N or O.
    Callers can exempt intact database fragments based on provenance.
    """
    hits = []

    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) not in {3, 4}:
            continue

        hetero_count = sum(mol.GetAtomWithIdx(i).GetAtomicNum() in {7, 8} for i in ring)

        if hetero_count >= 1:
            hits.append(tuple(ring))

    return hits


def find_invalid_azide_connections(mol: Chem.Mol) -> List[Tuple[int, ...]]:
    """
    Check that each azide has the following connectivity:
    external atom-N=[N+]=[N-]

    Requirements:
    - The neutral terminal N has exactly one external heavy-atom neighbor;
    - The central N+ has no additional neighbors;
    - The terminal N- has no additional neighbors;
    - Carbon is preferred as the external atom.
    """
    invalid = []

    for match in mol.GetSubstructMatches(SMARTS["azide"]):
        ext_idx, n1_idx, n2_idx, n3_idx = match
        ext = mol.GetAtomWithIdx(ext_idx)
        n1 = mol.GetAtomWithIdx(n1_idx)
        n2 = mol.GetAtomWithIdx(n2_idx)
        n3 = mol.GetAtomWithIdx(n3_idx)

        n1_external = [x for x in heavy_neighbors(n1) if x.GetIdx() != n2_idx]
        n2_external = [x for x in heavy_neighbors(n2) if x.GetIdx() not in {n1_idx, n3_idx}]
        n3_external = [x for x in heavy_neighbors(n3) if x.GetIdx() != n2_idx]

        bad = False

        if len(n1_external) != 1:
            bad = True

        if n2_external or n3_external:
            bad = True

        if ext.GetAtomicNum() != 6:
            bad = True

        if bad:
            invalid.append(tuple(match))

    return invalid


class AttachmentRole(str, Enum):
    C_SP3 = "C_sp3"
    C_SP2 = "C_sp2"
    C_AROMATIC = "C_aromatic"
    N_AMINO = "N_amino"
    N_RING = "N_ring"
    N_AZIDE_TERMINAL = "N_azide_terminal"
    O_ETHER = "O_ether"
    O_ESTER = "O_ester"
    O_NITRATE = "O_nitrate"
    O_HYDROXY = "O_hydroxy"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


def infer_attachment_role(atom: rdchem.Atom) -> AttachmentRole:
    if not is_allowed_attachment_atom(atom):
        return AttachmentRole.BLOCKED

    if atom.GetAtomicNum() == 6:
        if atom.GetIsAromatic():
            return AttachmentRole.C_AROMATIC
        if atom.GetHybridization() == rdchem.HybridizationType.SP3:
            return AttachmentRole.C_SP3
        return AttachmentRole.C_SP2

    if atom.GetAtomicNum() == 7:
        if is_azide_terminal_connection_n(atom):
            return AttachmentRole.N_AZIDE_TERMINAL
        if atom.IsInRing():
            return AttachmentRole.N_RING
        return AttachmentRole.N_AMINO

    if atom.GetAtomicNum() == 8:
        o_type = classify_oxygen(atom)
        if o_type == OxygenType.NITRATE_O:
            return AttachmentRole.O_NITRATE
        if o_type == OxygenType.ESTER_O:
            return AttachmentRole.O_ESTER
        if o_type == OxygenType.ETHER_O:
            return AttachmentRole.O_ETHER
        if o_type == OxygenType.HYDROXY_O:
            return AttachmentRole.O_HYDROXY
        return AttachmentRole.BLOCKED

    return AttachmentRole.UNKNOWN


ALLOWED_ROLE_PAIRS: Set[frozenset] = {
    frozenset({AttachmentRole.C_SP3, AttachmentRole.C_SP3}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.C_SP2}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.C_AROMATIC}),
    frozenset({AttachmentRole.C_SP2, AttachmentRole.C_SP2}),
    frozenset({AttachmentRole.C_SP2, AttachmentRole.C_AROMATIC}),
    frozenset({AttachmentRole.C_AROMATIC, AttachmentRole.C_AROMATIC}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.N_AMINO}),
    frozenset({AttachmentRole.C_SP2, AttachmentRole.N_AMINO}),
    frozenset({AttachmentRole.C_AROMATIC, AttachmentRole.N_AMINO}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.N_RING}),
    frozenset({AttachmentRole.C_SP2, AttachmentRole.N_RING}),
    frozenset({AttachmentRole.C_AROMATIC, AttachmentRole.N_RING}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.O_ETHER}),
    frozenset({AttachmentRole.C_AROMATIC, AttachmentRole.O_ETHER}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.O_ESTER}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.O_HYDROXY}),
    frozenset({AttachmentRole.C_SP3, AttachmentRole.O_NITRATE}),
}


def attachment_pair_allowed(
    atom_a: rdchem.Atom,
    atom_b: rdchem.Atom,
    bond_type: rdchem.BondType = rdchem.BondType.SINGLE,
) -> Tuple[bool, str]:
    """
    Check two attachment sites for compatibility before creating a bond.

    This conservative check:
    - Allows only single bonds between fragments by default;
    - Treats motifs such as N=N and N=[N+]=[N-] as intact fixed fragments;
    - Does not join two free oxygen atoms to form O-O.
    """
    role_a = infer_attachment_role(atom_a)
    role_b = infer_attachment_role(atom_b)

    if role_a == AttachmentRole.BLOCKED or role_b == AttachmentRole.BLOCKED:
        return False, f"Prohibited attachment site: {role_a.value}, {role_b.value}"

    if bond_type != rdchem.BondType.SINGLE:
        return False, "Only single bonds may join fragments. Keep double- or triple-bonded groups intact."

    if atom_a.GetAtomicNum() == 8 and atom_b.GetAtomicNum() == 8:
        return False, "Cannot join free oxygen atoms. Peroxides require an intact allowlisted fragment."

    pair = frozenset({role_a, role_b})
    if pair not in ALLOWED_ROLE_PAIRS:
        return False, f"Attachment role pair not allowed: {role_a.value} - {role_b.value}"

    return True, "Connection allowed"


def validate_molecule(
    smiles_or_mol,
    config: Optional[RuleConfig] = None,
) -> ValidationResult:
    config = config or RuleConfig()

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    if isinstance(smiles_or_mol, Chem.Mol):
        try:
            mol = Chem.Mol(smiles_or_mol)
            Chem.SanitizeMol(mol)
        except Exception:
            return ValidationResult(
                smiles=None,
                valid=False,
                hard_violations=[
                    RuleMessage(
                        "BASIC_001",
                        Severity.HARD,
                        "RDKit sanitization failed.",
                    )
                ],
            )
    else:
        mol = safe_mol_from_smiles(str(smiles_or_mol))
        if mol is None:
            return ValidationResult(
                smiles=str(smiles_or_mol),
                valid=False,
                hard_violations=[
                    RuleMessage(
                        "BASIC_001",
                        Severity.HARD,
                        "SMILES parsing or RDKit sanitization failed.",
                    )
                ],
            )

    result = ValidationResult(
        smiles=canonical_smiles(mol),
        valid=True,
    )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    if heavy_atom_components(mol) != 1:
        result.add(
            RuleMessage(
                "BASIC_002",
                Severity.HARD,
                "The molecule contains disconnected components.",
            )
        )

    charge = formal_charge(mol)
    if config.require_neutral and charge != 0:
        result.add(
            RuleMessage(
                "BASIC_003",
                Severity.HARD,
                f"Nonionic mode requires zero net formal charge; got {charge}.",
            )
        )

    # radicals = radical_electron_count(mol)
    # if radicals > 0:
    #     result.add(
    #         RuleMessage(
    #             "BASIC_004",
    #             Severity.HARD,
    #         )
    #     )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    n_graph = nonring_n_graph(mol)
    longest_n_path = longest_simple_path_in_small_graph(n_graph)

    if len(longest_n_path) > config.max_nonring_n_path:
        if (
            len(longest_n_path) == 4
            and config.allow_nonring_n4_whitelist
            and is_whitelisted_conjugated_n4(mol, longest_n_path)
        ):
            result.add(
                RuleMessage(
                    "NCHAIN_002",
                    Severity.WHITELIST,
                    "Found an allowlisted conjugated N-N=N-N bridge.",
                    tuple(longest_n_path),
                )
            )
        else:
            result.add(
                RuleMessage(
                    "NCHAIN_001",
                    Severity.HARD,
                    f"Found {len(longest_n_path)} consecutive non-ring N atoms; limit: "
                    f"{config.max_nonring_n_path}.",
                    tuple(longest_n_path),
                )
            )

    for idx, neighbors in n_graph.items():
        if len(neighbors) >= 3:
            result.add(
                RuleMessage(
                    "NCHAIN_003",
                    Severity.HARD,
                    "A non-ring N has at least three N neighbors, forming a prohibited branch.",
                    (idx, *sorted(neighbors)),
                )
            )

    # -------------------------------------------------------------------------
    # O-O
    # -------------------------------------------------------------------------
    peroxide_matches = mol.GetSubstructMatches(SMARTS["peroxide"])
    for match in peroxide_matches:
        if config.allow_peroxide:
            result.add(
                RuleMessage(
                    "OXYGEN_001",
                    Severity.SOFT,
                    "O-O peroxide bond detected; only intact allowlisted peroxide fragments are permitted.",
                    tuple(match),
                    config.soft_penalty_peroxide,
                )
            )
        else:
            result.add(
                RuleMessage(
                    "OXYGEN_001",
                    Severity.HARD,
                    "O-O bond detected. Normal generation mode prohibits new O-O bonds.",
                    tuple(match),
                )
            )

    # -------------------------------------------------------------------------
    # N-O-N
    # -------------------------------------------------------------------------
    for path in find_nonring_n_o_n_paths(mol):
        result.add(
            RuleMessage(
                "OXYGEN_002",
                Severity.HARD,
                "Found a non-ring N-O-N bridge.",
                path,
            )
        )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # for path in find_special_c_o_n_paths(mol):
    #     if config.allow_rare_con:
    #         result.add(
    #             RuleMessage(
    #                 "OXYGEN_003",
    #                 Severity.WHITELIST,
    #                 path,
    #             )
    #         )
    #     else:
    #         result.add(
    #             RuleMessage(
    #                 "OXYGEN_003",
    #                 Severity.HARD,
    #                 path,
    #             )
    #         )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    for match in find_invalid_azide_connections(mol):
        result.add(
            RuleMessage(
                "AZIDE_001",
                Severity.HARD,
                "Azide connectivity violates the scaffold-N=[N+]=[N-] leaf fragment rule.",
                match,
            )
        )

    azide_count = count_azide_groups(mol)
    if azide_count >= 2:
        result.add(
            RuleMessage(
                "AZIDE_002",
                Severity.SOFT,
                f"The molecule contains {azide_count} azide groups, which may significantly increase sensitivity.",
                penalty=config.soft_penalty_multiple_azide * (azide_count - 1),
            )
        )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue

        n_nitro = nitro_count_on_carbon(atom)

        if n_nitro >= 4:
            result.add(
                RuleMessage(
                    "NITRO_001",
                    Severity.HARD,
                    "A carbon has four or more nitro groups.",
                    (atom.GetIdx(),),
                )
            )

        elif n_nitro == 3:
            if is_valid_trinitro_carbon(atom):
                result.add(
                    RuleMessage(
                        "NITRO_002",
                        Severity.WHITELIST,
                        "A carbon with three nitro groups meets the criteria. Treat it as an intact fixed fragment.",
                        (atom.GetIdx(),),
                    )
                )
            else:
                result.add(
                    RuleMessage(
                        "NITRO_003",
                        Severity.HARD,
                        "A carbon with three nitro groups must be neutral, sp3, non-ring and singly connected to the scaffold.",
                        (atom.GetIdx(),),
                    )
                )

        elif n_nitro == 2:
            if atom.IsInRing() or atom.GetHybridization() != rdchem.HybridizationType.SP3:
                result.add(
                    RuleMessage(
                        "NITRO_004",
                        Severity.SOFT,
                        "Found an atypical gem-dinitro carbon.",
                        (atom.GetIdx(),),
                        config.soft_penalty_crowded_nitro,
                    )
                )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    if config.reject_small_heterorings:
        for ring in find_small_heterorings(mol):
            result.add(
                RuleMessage(
                    "RING_001",
                    Severity.WHITELIST,
                    "Three- or four-membered N/O ring detected. Only intact allowlisted database fragments are permitted.",
                    ring,
                )
            )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    nn_single_count = count_nonring_nn_single_bonds(mol)
    if nn_single_count >= 2:
        result.add(
            RuleMessage(
                "SOFT_001",
                Severity.SOFT,
                f"Found {nn_single_count} non-ring N-N single bonds.",
                penalty=config.soft_penalty_multiple_nn * (nn_single_count - 1),
            )
        )

    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    flexible_bridge_count = 0

    for atom in mol.GetAtoms():
        if atom.IsInRing():
            continue

        if atom.GetAtomicNum() == 8:
            o_type = classify_oxygen(atom)
            if o_type in {
                OxygenType.ETHER_O,
                OxygenType.ESTER_O,
                OxygenType.NITRATE_O,
            }:
                flexible_bridge_count += 1

        elif atom.GetAtomicNum() == 6:
            if (
                atom.GetHybridization() == rdchem.HybridizationType.SP3
                and atom.GetTotalNumHs() == 2
                and len(heavy_neighbors(atom)) == 2
            ):
                flexible_bridge_count += 1

    if flexible_bridge_count >= 4:
        result.add(
            RuleMessage(
                "SOFT_002",
                Severity.SOFT,
                f"Found {flexible_bridge_count} flexible O/CH2 bridges, which may lower density and increase conformational freedom.",
                penalty=config.soft_penalty_flexible_bridge * (flexible_bridge_count - 3),
            )
        )

    return result.finalize()


def validate_smiles_list(
    smiles_list: Iterable[str],
    config: Optional[RuleConfig] = None,
) -> List[Dict]:
    output = []

    for smiles in smiles_list:
        result = validate_molecule(smiles, config=config)
        output.append(result.to_dict())

    return output


def print_validation_result(result: ValidationResult) -> None:
    print("=" * 80)
    print("SMILES:", result.smiles)
    print("Passed:", result.valid)
    print("Total soft penalty:", result.total_penalty)

    if result.hard_violations:
        print("\n[Hard violations]")
        for item in result.hard_violations:
            print(f"- {item.rule_id}: {item.message}; atoms={item.atom_indices}")

    if result.whitelist_hits:
        print("\n[Allowlisted structures]")
        for item in result.whitelist_hits:
            print(f"- {item.rule_id}: {item.message}; atoms={item.atom_indices}")

    if result.soft_warnings:
        print("\n[Soft constraints]")
        for item in result.soft_warnings:
            print(
                f"- {item.rule_id}: {item.message}; "
                f"penalty={item.penalty}; atoms={item.atom_indices}"
            )


if __name__ == "__main__":
    test_smiles = [
        "Cc1c([N+](=O)[O-])cc([N+](=O)[O-])cc1[N+](=O)[O-]",
        "O=[N+]([O-])OCC",
        "CCN=[N+]=[N-]",
        "CCOOC",
        "CNNNNC",
        "Nc1nnnn1",
    ]

    cfg = RuleConfig(
        allow_peroxide=False,
        allow_rare_con=False,
        require_neutral=True,
    )

    for smi in test_smiles:
        print_validation_result(validate_molecule(smi, cfg))


def strict_generation_config() -> RuleConfig:
    """Return the strict rule configuration used by training and generation.

    The same configuration must be used for preprocessing candidates, tree
    decoding feasibility checks and atom-level generation, otherwise the model
    can be trained on candidates that are impossible to generate later.
    """
    return RuleConfig(
        allow_peroxide=False,
        allow_rare_con=False,
        allow_nonring_n4_whitelist=False,
        require_neutral=True,
        max_nonring_n_path=3,
        reject_small_heterorings=True,
    )


def assembly_candidate_allowed(
    smiles_or_mol, config: Optional[RuleConfig] = None
) -> Tuple[bool, ValidationResult]:
    """Hard validation for one fully assembled local/global candidate."""
    result = validate_molecule(smiles_or_mol, config or strict_generation_config())
    return bool(result.valid), result


def filter_assembly_candidates(candidates, config: Optional[RuleConfig] = None):
    """Filter ``enum_assemble`` output while preserving candidate order.

    Parameters
    ----------
    candidates:
        Sequence of ``(smiles, attachment_map)`` pairs.

    Returns
    -------
    filtered, kept_indices, rejected
        ``kept_indices`` permits callers to align auxiliary tensors such as
        aromaticity scores with the filtered candidates.
    """
    cfg = config or strict_generation_config()
    filtered, kept_indices, rejected = [], [], []
    for idx, item in enumerate(candidates):
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            rejected.append((idx, None, "malformed candidate"))
            continue
        smi, amap = item[0], item[1]
        allowed, result = assembly_candidate_allowed(smi, cfg)
        if allowed:
            filtered.append((smi, amap))
            kept_indices.append(idx)
        else:
            rejected.append((idx, smi, [x.rule_id for x in result.hard_violations]))
    return filtered, kept_indices, rejected
