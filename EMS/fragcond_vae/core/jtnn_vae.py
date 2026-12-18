import torch
import torch.nn as nn
import torch.nn.functional as F
from .mol_tree import MolTree
from .nnutils import create_var, set_default_device
from .jtnn_enc import JTNNEncoder
from .jtnn_dec import JTNNDecoder
from .mpn import MPN
from .jtmpn import JTMPN
from ..data.datautils import tensorize
from ..chemistry.chemutils import (
    enum_assemble,
    set_atommap,
    copy_edit_mol,
    attach_single_bond_child,
    is_special_leaf_fragment,
)
import rdkit.Chem as Chem
import copy
from ..chemistry.fix import fix_missing_h_from_smiles
from ..chemistry.connection_rules import (
    assembly_candidate_allowed,
    filter_assembly_candidates,
)


class JTNNVAE(nn.Module):
    def __init__(self, vocab, hidden_size, latent_size, depthT, depthG):
        super(JTNNVAE, self).__init__()
        self.vocab = vocab
        self.hidden_size = hidden_size
        self.latent_size = latent_size = latent_size // 2  # Tree and Mol has two vectors

        self.jtnn = JTNNEncoder(hidden_size, depthT, nn.Embedding(vocab.size(), hidden_size))
        self.decoder = JTNNDecoder(
            vocab, hidden_size, latent_size, nn.Embedding(vocab.size(), hidden_size)
        )

        self.jtmpn = JTMPN(hidden_size, depthG)
        self.mpn = MPN(hidden_size, depthG)

        self.A_assm = nn.Linear(latent_size, hidden_size, bias=False)
        self.assm_loss = nn.CrossEntropyLoss(reduction="sum")

        self.T_mean = nn.Linear(hidden_size, latent_size)
        self.T_var = nn.Linear(hidden_size, latent_size)
        self.G_mean = nn.Linear(hidden_size, latent_size)
        self.G_var = nn.Linear(hidden_size, latent_size)

    def encode(self, jtenc_holder, mpn_holder):
        set_default_device(next(self.parameters()).device)
        tree_vecs, tree_mess = self.jtnn(*jtenc_holder)
        mol_vecs = self.mpn(*mpn_holder)
        return tree_vecs, tree_mess, mol_vecs

    def encode_from_smiles(self, smiles_list):
        tree_batch = [MolTree(s) for s in smiles_list]
        _, jtenc_holder, mpn_holder, _, _ = tensorize(tree_batch, self.vocab, assm=False)
        tree_vecs, _, mol_vecs = self.encode(jtenc_holder, mpn_holder)
        return torch.cat([tree_vecs, mol_vecs], dim=-1)

    def encode_latent(self, jtenc_holder, mpn_holder):
        tree_vecs, _ = self.jtnn(*jtenc_holder)
        mol_vecs = self.mpn(*mpn_holder)
        tree_mean = self.T_mean(tree_vecs)
        mol_mean = self.G_mean(mol_vecs)
        tree_var = -torch.abs(self.T_var(tree_vecs))
        mol_var = -torch.abs(self.G_var(mol_vecs))
        return torch.cat([tree_mean, mol_mean], dim=1), torch.cat([tree_var, mol_var], dim=1)

    def rsample(self, z_vecs, W_mean, W_var):
        batch_size = z_vecs.size(0)
        z_mean = W_mean(z_vecs)
        z_log_var = -torch.abs(W_var(z_vecs))  # Following Mueller et al.
        kl_loss = (
            -0.5 * torch.sum(1.0 + z_log_var - z_mean * z_mean - torch.exp(z_log_var)) / batch_size
        )
        epsilon = create_var(torch.randn_like(z_mean))
        z_vecs = z_mean + torch.exp(z_log_var / 2) * epsilon
        return z_vecs, kl_loss

    def sample_prior(self, frag_batch, prob_decode=False):
        device = next(self.parameters()).device
        set_default_device(device)
        z_tree = torch.randn(1, self.latent_size, device=device)
        z_mol = torch.randn(1, self.latent_size, device=device)
        return self.decode(z_tree, z_mol, frag_batch, prob_decode)

    def forward(self, x_batch, beta):
        set_default_device(next(self.parameters()).device)
        x_batch, x_jtenc_holder, x_mpn_holder, x_jtmpn_holder, frag_batch = x_batch
        x_tree_vecs, x_tree_mess, x_mol_vecs = self.encode(x_jtenc_holder, x_mpn_holder)
        z_tree_vecs, tree_kl = self.rsample(x_tree_vecs, self.T_mean, self.T_var)
        z_mol_vecs, mol_kl = self.rsample(x_mol_vecs, self.G_mean, self.G_var)

        kl_div = tree_kl + mol_kl
        word_loss, topo_loss, word_acc, topo_acc = self.decoder(x_batch, z_tree_vecs, frag_batch)
        assm_loss, assm_acc = self.assm(x_batch, x_jtmpn_holder, z_mol_vecs, x_tree_mess)

        # Standard JT-VAE objective: local tree word/topology prediction,
        # atom-level assembly and KL regularization.  The previous whole-tree
        # fingerprint auxiliary objective has intentionally been removed.
        total_loss = word_loss + topo_loss + assm_loss + beta * kl_div
        return total_loss, kl_div.item(), word_acc, topo_acc, assm_acc

    def assm(self, mol_batch, jtmpn_holder, x_mol_vecs, x_tree_mess):
        jtmpn_holder, batch_idx = jtmpn_holder

        # No assembly candidates in this mini-batch.
        # Keep JT-VAE training valid: assm_loss = 0, assm_acc = 0.
        if jtmpn_holder is None or batch_idx is None or batch_idx.numel() == 0:
            zero_loss = x_mol_vecs.sum() * 0.0
            return zero_loss, 0.0

        fatoms, fbonds, agraph, bgraph, scope = jtmpn_holder
        batch_idx = create_var(batch_idx, device=x_mol_vecs.device)

        cand_vecs = self.jtmpn(fatoms, fbonds, agraph, bgraph, scope, x_tree_mess)

        x_mol_vecs = x_mol_vecs.index_select(0, batch_idx)
        x_mol_vecs = self.A_assm(x_mol_vecs)  # bilinear
        scores = torch.bmm(x_mol_vecs.unsqueeze(1), cand_vecs.unsqueeze(-1)).view(-1)

        cnt, tot, acc = 0, 0, 0
        all_loss = []
        for i, mol_tree in enumerate(mol_batch):
            comp_nodes = [
                node for node in mol_tree.nodes if len(node.cands) > 1 and not node.is_leaf
            ]
            cnt += len(comp_nodes)
            for node in comp_nodes:
                label = node.cands.index(node.label)
                ncand = len(node.cands)
                cur_score = scores.narrow(0, tot, ncand)
                tot += ncand

                if cur_score.data[label] >= cur_score.max().item():
                    acc += 1

                label = create_var(torch.LongTensor([label]), device=cur_score.device)
                all_loss.append(self.assm_loss(cur_score.view(1, -1), label))

        if len(all_loss) == 0 or cnt == 0:
            zero_loss = x_mol_vecs.sum() * 0.0
            return zero_loss, 0.0

        all_loss = sum(all_loss) / len(mol_batch)
        return all_loss, acc * 1.0 / cnt

    def fix_missing_h_atoms(self, mol, verbose=False):
        """
        Identify and repair atoms missing hydrogens after assembly.

        Cases:
        1. Unexpected [CH] in generated SMILES;
        2. Neutral, non-aromatic carbon with total valence below 4;
        3. Neutral, non-aromatic nitrogen with total valence below 3;
        4. Neutral, non-aromatic oxygen with total valence below 2.

        Repair rules:
        - Add hydrogen only to atoms below their usual valence;
        - Skip charged atoms such as [N+] and [O-];
        - Skip aromatic atoms;
        - Do not exceed common valences;
        - Prioritize carbon because missing hydrogen on [CH] is the most common issue.
        """

        if mol is None:
            return None

        rw = Chem.RWMol(mol)

        normal_valence = {
            "C": 4,
            "N": 3,
            "O": 2,
        }

        abnormal_atoms = []

        for atom in rw.GetAtoms():
            atom.SetAtomMapNum(0)

            symbol = atom.GetSymbol()

            if symbol not in normal_valence:
                continue

            if atom.GetFormalCharge() != 0:
                continue

            if atom.GetIsAromatic():
                continue

            try:
                atom.SetNoImplicit(True)
                atom.UpdatePropertyCache(strict=False)
            except Exception:
                pass

            explicit_valence = atom.GetExplicitValence()
            explicit_h = atom.GetNumExplicitHs()
            total_valence = explicit_valence + explicit_h

            target_valence = normal_valence[symbol]
            missing_h = target_valence - total_valence

            if missing_h > 0:
                abnormal_atoms.append(
                    {
                        "idx": atom.GetIdx(),
                        "symbol": symbol,
                        "explicit_valence": explicit_valence,
                        "explicit_h": explicit_h,
                        "missing_h": missing_h,
                    }
                )

        priority = {"C": 0, "N": 1, "O": 2}
        abnormal_atoms.sort(key=lambda x: priority[x["symbol"]])

        for info in abnormal_atoms:
            atom = rw.GetAtomWithIdx(info["idx"])
            add_h = int(info["missing_h"])

            if verbose:
                print(
                    "[FIX H]",
                    "idx =",
                    info["idx"],
                    "symbol =",
                    info["symbol"],
                    "explicit_valence =",
                    info["explicit_valence"],
                    "explicit_h =",
                    info["explicit_h"],
                    "add_H =",
                    add_h,
                )

            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + add_h)
            atom.SetNoImplicit(True)

        try:
            fixed = rw.GetMol()
            fixed.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(fixed)

            fixed = Chem.MolFromSmiles(Chem.MolToSmiles(fixed, canonical=True, isomericSmiles=True))

            return fixed

        except Exception as e:
            if verbose:
                print("[FIX H FAILED]", e)
            return None

    def decode(
        self,
        x_tree_vecs,
        x_mol_vecs,
        frag_batch=None,
        prob_decode=False,
        *,
        tree_beam_size=5,
    ):
        """Predict a fragment tree from latent vectors and assemble the molecule."""
        device = next(self.parameters()).device
        set_default_device(device)
        x_tree_vecs = x_tree_vecs.to(device)
        x_mol_vecs = x_mol_vecs.to(device)
        assert x_tree_vecs.size(0) == 1 and x_mol_vecs.size(0) == 1

        pred_root, pred_nodes = self.decoder.decode(
            x_tree_vecs,
            frag_batch,
            prob_decode=prob_decode,
            beam_size=tree_beam_size,
        )

        if pred_root is None or pred_nodes is None or len(pred_nodes) == 0:
            return None

        # Defensive exact-fragment check.  Tree decoding is constrained by the
        # same multiset, but this makes failures explicit rather than allowing a
        # later assembly result to be interpreted as a reconstruction.
        if frag_batch is not None:
            pred_frag = {}
            for node in pred_nodes:
                wid = int(node.wid)
                pred_frag[wid] = pred_frag.get(wid, 0) + 1
            cond_frag = {int(k): int(v) for k, v in frag_batch.items() if int(v) > 0}
            if pred_frag != cond_frag:
                return None

        if len(pred_nodes) == 1:
            return pred_root.smiles

        # Reset atom maps and derive final leaf flags from the completed,
        # undirected predicted tree.  A special functional group must have
        # degree <= 1 in a free-decoded tree.
        for i, node in enumerate(pred_nodes):
            node.idx = i
            node.nid = i + 1
            special_leaf = bool(is_special_leaf_fragment(node.mol))
            node.is_special_leaf = special_leaf
            node.is_leaf = len(node.neighbors) <= 1
            if special_leaf and len(node.neighbors) > 1:
                return None
            if len(node.neighbors) > 1:
                set_atommap(node.mol, node.nid)
            else:
                set_atommap(node.mol, 0)

        scope = [(0, len(pred_nodes))]
        jtenc_holder, mess_dict = JTNNEncoder.tensorize_nodes(pred_nodes, scope)
        _, tree_mess = self.jtnn(*jtenc_holder)
        tree_mess = (tree_mess, mess_dict)
        x_mol_vecs = self.A_assm(x_mol_vecs).squeeze(0)

        cur_mol = copy_edit_mol(pred_root.mol)
        global_amap = [{}] + [{} for _ in pred_nodes]
        global_amap[pred_root.nid] = {
            atom.GetIdx(): atom.GetIdx() for atom in pred_root.mol.GetAtoms()
        }

        cur_mol, _ = self.dfs_assemble(
            tree_mess,
            x_mol_vecs,
            pred_nodes,
            cur_mol,
            global_amap,
            [],
            pred_root,
            None,
            frag_batch,
            prob_decode,
            check_aroma=True,
        )
        if cur_mol is None:
            return None

        try:
            mol = cur_mol.GetMol()
            set_atommap(mol)
            smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None

            # Keep the original post-processing used by this project for
            # under-valenced neutral atoms after single-bond attachment.
            fixed_mol = fix_missing_h_from_smiles(mol)
            if fixed_mol is not None:
                mol = fixed_mol

            allowed, _ = assembly_candidate_allowed(mol)
            if not allowed:
                return None
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        except Exception:
            return None

    def dfs_assemble(
        self,
        y_tree_mess,
        x_mol_vecs,
        all_nodes,
        cur_mol,
        global_amap,
        fa_amap,
        cur_node,
        fa_node,
        frag_batch=None,
        prob_decode=False,
        check_aroma=True,
    ):
        """Assembly search. Candidate semantics are single-bond attachment triples:
        (neighbor_nid, center_atom_idx, neighbor_atom_idx).
        """
        fa_nid = fa_node.nid if fa_node is not None else -1
        prev_nodes = [fa_node] if fa_node is not None else []
        children = [nei for nei in cur_node.neighbors if nei.nid != fa_nid]
        singletons = [nei for nei in children if nei.mol.GetNumAtoms() == 1]
        others = sorted(
            [nei for nei in children if nei.mol.GetNumAtoms() > 1],
            key=lambda x: x.mol.GetNumAtoms(),
            reverse=True,
        )
        neighbors = singletons + others

        cur_amap = [(fa_nid, a2, a1) for nid, a1, a2 in fa_amap if nid == cur_node.nid]
        cands, aroma_score = enum_assemble(cur_node, neighbors, prev_nodes, cur_amap)
        cands, kept_indices, _ = filter_assembly_candidates(cands)
        if len(cands) == 0:
            return None, cur_mol

        # Keep aromaticity scores exactly aligned with the candidates that
        # survived the unified energetic-connection rules.
        if torch.is_tensor(aroma_score):
            index = torch.as_tensor(kept_indices, dtype=torch.long, device=aroma_score.device)
            aroma_score = aroma_score.index_select(0, index)
        else:
            aroma_score = torch.tensor([aroma_score[i] for i in kept_indices], dtype=torch.float)

        cand_smiles, cand_amap = zip(*cands)
        cands_for_score = [(smi, all_nodes, cur_node) for smi in cand_smiles]

        if len(cands_for_score) > 1:
            fatoms, fbonds, agraph, bgraph, scope = JTMPN.tensorize(cands_for_score, y_tree_mess[1])
            cand_vecs = self.jtmpn(fatoms, fbonds, agraph, bgraph, scope, y_tree_mess[0])
            scores = torch.mv(cand_vecs, x_mol_vecs) + aroma_score.to(cand_vecs.device)
        else:
            scores = torch.tensor([1.0], device=x_mol_vecs.device)

        if prob_decode:
            probs = F.softmax(scores.view(1, -1), dim=1).squeeze()
            cand_order = torch.multinomial(probs, num_samples=probs.numel(), replacement=False)
        else:
            _, cand_order = torch.sort(scores, descending=True)

        backup_mol = Chem.RWMol(cur_mol)
        best_partial_mol = cur_mol

        for rank in range(cand_order.numel()):
            cand_id = cand_order[rank].item()
            pred_amap = cand_amap[cand_id]
            cur_mol_try = Chem.RWMol(backup_mol)
            new_global_amap = copy.deepcopy(global_amap)
            ok = True

            # Attach all children described by candidate single-bond triples.
            for nei_id, ctr_atom, nei_atom in pred_amap:
                if nei_id == fa_nid:
                    continue
                child = None
                for n in children:
                    if n.nid == nei_id:
                        child = n
                        break
                if child is None:
                    continue
                if (
                    cur_node.nid >= len(new_global_amap)
                    or ctr_atom not in new_global_amap[cur_node.nid]
                ):
                    ok = False
                    break
                try:
                    cur_mol_try = attach_single_bond_child(
                        cur_mol_try, cur_node, child, ctr_atom, nei_atom, new_global_amap
                    )
                except Exception:
                    ok = False
                    break
            if not ok:
                continue

            try:
                test_mol = Chem.MolFromSmiles(
                    Chem.MolToSmiles(cur_mol_try.GetMol(), canonical=True, isomericSmiles=True)
                )
                if test_mol is None:
                    continue
                allowed, _ = assembly_candidate_allowed(test_mol)
                if not allowed:
                    continue
            except Exception:
                continue

            failed = False
            partial = cur_mol_try
            for nei_node in children:
                if nei_node.is_leaf:
                    continue
                tmp_mol, tmp_partial = self.dfs_assemble(
                    y_tree_mess,
                    x_mol_vecs,
                    all_nodes,
                    cur_mol_try,
                    new_global_amap,
                    pred_amap,
                    nei_node,
                    cur_node,
                    frag_batch,
                    prob_decode,
                    check_aroma,
                )
                if tmp_mol is None:
                    failed = True
                    partial = tmp_partial if tmp_partial is not None else partial
                    break
                cur_mol_try = tmp_mol
                partial = tmp_mol
            if failed:
                best_partial_mol = partial
                continue
            return cur_mol_try, cur_mol_try
        return None, best_partial_mol

    def reconstruct(self, smiles_list, prob_decode=False, *, tree_beam_size=5):
        """Reconstruct molecules using the decoder's predicted fragment trees."""
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]

        tree_batch = [MolTree(s) for s in smiles_list]
        for mol_tree in tree_batch:
            mol_tree.recover()
            mol_tree.assemble()

        _, jtenc_holder, mpn_holder, _, frag_batch = tensorize(tree_batch, self.vocab, assm=False)
        tree_vecs, _, mol_vecs = self.encode(jtenc_holder, mpn_holder)
        tree_mean = self.T_mean(tree_vecs)
        mol_mean = self.G_mean(mol_vecs)

        decoded = []
        for i in range(len(smiles_list)):
            smi = self.decode(
                tree_mean[i : i + 1],
                mol_mean[i : i + 1],
                frag_batch[i],
                prob_decode=prob_decode,
                tree_beam_size=tree_beam_size,
            )
            decoded.append(smi)
        return decoded if len(decoded) > 1 else decoded[0]
