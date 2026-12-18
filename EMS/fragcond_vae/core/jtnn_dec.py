import torch
import torch.nn as nn
import torch.nn.functional as F
from .mol_tree import MolTreeNode
from .nnutils import create_var, GRU
from ..chemistry.chemutils import enum_assemble, set_atommap, is_special_leaf_fragment
from rdkit import Chem
from ..chemistry.connection_rules import filter_assembly_candidates

MAX_NB = 15
MAX_DECODE_LEN = 100


class JTNNDecoder(nn.Module):
    """
    Single-Bond JT-VAE decoder.

    This keeps the original JT-VAE tree-decoder training logic:
        word prediction loss + topology stop loss
    but the fragment condition is enforced by frag_batch.

    Assembly is NOT done here. This decoder only predicts the fragment tree.
    The final atom-level single-bond connection is handled in JTNNVAE.dfs_assemble
    and ranked by JTMPN/assm_loss, consistent with the original JT-VAE paradigm.
    """

    def __init__(self, vocab, hidden_size, latent_size, embedding):
        super(JTNNDecoder, self).__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab.size()
        self.vocab = vocab
        self.embedding = embedding
        self.ring_ring_penalty = 3.0

        self.W_z = nn.Linear(2 * hidden_size, hidden_size)
        self.U_r = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_r = nn.Linear(hidden_size, hidden_size)
        self.W_h = nn.Linear(2 * hidden_size, hidden_size)

        self.W = nn.Linear(hidden_size + latent_size, hidden_size)
        self.U = nn.Linear(hidden_size + latent_size, hidden_size)
        self.U_i = nn.Linear(2 * hidden_size, hidden_size)

        self.W_o = nn.Linear(hidden_size, self.vocab_size)
        self.U_o = nn.Linear(hidden_size, 1)

        self.pred_loss = nn.CrossEntropyLoss(reduction="sum")
        self.stop_loss = nn.BCEWithLogitsLoss(reduction="sum")

        # Optional conditional dropout. Default = strictly use frag_batch.
        self.cond_drop_prob = 0.0
        self.cond_drop_mode = "mask"

    def aggregate(self, hiddens, contexts, x_tree_vecs, mode):
        if mode == "word":
            V, V_o = self.W, self.W_o
        elif mode == "stop":
            V, V_o = self.U, self.U_o
        else:
            raise ValueError("aggregate mode is wrong")
        tree_contexts = x_tree_vecs.index_select(0, contexts)
        input_vec = torch.cat([hiddens, tree_contexts], dim=-1)
        output_vec = F.relu(V(input_vec))
        return V_o(output_vec)

    # ------------------------------------------------------------------
    # Fragment-condition utilities
    # ------------------------------------------------------------------
    def _vocab_smiles(self, wid):
        if hasattr(self.vocab, "get_smiles"):
            return self.vocab.get_smiles(int(wid))
        if hasattr(self.vocab, "vocab"):
            return self.vocab.vocab[int(wid)]
        raise AttributeError("vocab must provide get_smiles() or vocab list")

    def _is_ring_wid(self, wid, cache):
        wid = int(wid)
        if wid in cache:
            return cache[wid]
        smi = self._vocab_smiles(wid)
        mol = Chem.MolFromSmiles(smi)
        cache[wid] = bool(mol is not None and mol.GetRingInfo().NumRings() > 0)
        return cache[wid]

    def _normalize_frag_item(self, frag_item):
        if frag_item is None:
            return None
        if isinstance(frag_item, dict):
            return {int(k): int(v) for k, v in frag_item.items() if int(v) > 0}
        if isinstance(frag_item, (list, tuple)):
            out = {}
            for wid in frag_item:
                wid = int(wid)
                out[wid] = out.get(wid, 0) + 1
            return out
        raise ValueError("frag_batch item must be dict/list/tuple")

    def _build_mask_from_remain(self, remain_dict, force_keep_wid=None):
        mask = torch.full((self.vocab_size,), -1e10)
        if remain_dict is None:
            mask.fill_(0.0)
        else:
            for wid, cnt in remain_dict.items():
                if cnt > 0:
                    mask[int(wid)] = 0.0

        if self.training and getattr(self, "cond_drop_prob", 0.0) > 0 and remain_dict is not None:
            p = float(self.cond_drop_prob)
            mode = getattr(self, "cond_drop_mode", "mask")
            if mode == "mask":
                random_open = torch.rand(self.vocab_size) < p
                mask[random_open] = 0.0
            elif mode == "frag":
                for wid in list(remain_dict.keys()):
                    if force_keep_wid is not None and int(wid) == int(force_keep_wid):
                        continue
                    if torch.rand(1).item() < p:
                        mask[int(wid)] = -1e10
            else:
                raise ValueError("cond_drop_mode must be 'mask' or 'frag'")

        if force_keep_wid is not None:
            mask[int(force_keep_wid)] = 0.0
        return create_var(mask)

    def _ring_ring_penalty_row(self, parent_wid, cache):
        penalty = torch.zeros(self.vocab_size)
        coef = float(getattr(self, "ring_ring_penalty", 0.0))
        if coef <= 0:
            return create_var(penalty)
        if not self._is_ring_wid(parent_wid, cache):
            return create_var(penalty)
        for wid in range(self.vocab_size):
            if self._is_ring_wid(wid, cache):
                penalty[wid] = -coef
        return create_var(penalty)

    # ------------------------------------------------------------------
    # Training: teacher-forced tree prediction with frag_batch mask
    # ------------------------------------------------------------------
    def forward(self, mol_batch, x_tree_vecs, frag_batch):
        pred_hiddens, pred_contexts, pred_targets = [], [], []
        stop_hiddens, stop_contexts, stop_targets = [], [], []
        pred_masks, rr_penalty_masks = [], []
        traces = []
        ring_cache = {}

        remain_frag_batch = [self._normalize_frag_item(x) for x in frag_batch]

        for mol_tree in mol_batch:
            s = []
            dfs(s, mol_tree.nodes[0], -1)
            traces.append(s)
            # Reset temporary directed-neighbor state, same as original JT-VAE.
            for node in mol_tree.nodes:
                node.neighbors = []

        batch_size = len(mol_batch)

        # Root prediction.
        pred_hiddens.append(create_var(torch.zeros(batch_size, self.hidden_size)))
        pred_targets.extend([mol_tree.nodes[0].wid for mol_tree in mol_batch])
        pred_contexts.append(create_var(torch.LongTensor(range(batch_size))))

        root_masks = []
        for i, mol_tree in enumerate(mol_batch):
            root_wid = mol_tree.nodes[0].wid
            root_masks.append(
                self._build_mask_from_remain(remain_frag_batch[i], force_keep_wid=root_wid)
            )
            if remain_frag_batch[i] is not None:
                if root_wid not in remain_frag_batch[i] or remain_frag_batch[i][root_wid] <= 0:
                    raise ValueError(
                        "frag_batch does not contain root wid=%s for sample %d" % (root_wid, i)
                    )
                remain_frag_batch[i][root_wid] -= 1
        pred_masks.append(torch.stack(root_masks, dim=0))
        rr_penalty_masks.append(create_var(torch.zeros(batch_size, self.vocab_size)))

        max_iter = max([len(tr) for tr in traces]) if len(traces) > 0 else 0
        padding = create_var(torch.zeros(self.hidden_size), False)
        h = {}

        for t in range(max_iter):
            prop_list, batch_list = [], []
            for i, plist in enumerate(traces):
                if t < len(plist):
                    prop_list.append(plist[t])
                    batch_list.append(i)

            cur_x, cur_h_nei, cur_o_nei = [], [], []
            for node_x, real_y, _ in prop_list:
                cur_nei = [
                    h[(node_y.idx, node_x.idx)]
                    for node_y in node_x.neighbors
                    if node_y.idx != real_y.idx
                ]
                cur_h_nei.extend(cur_nei)
                cur_h_nei.extend([padding] * (MAX_NB - len(cur_nei)))

                cur_nei = [h[(node_y.idx, node_x.idx)] for node_y in node_x.neighbors]
                cur_o_nei.extend(cur_nei)
                cur_o_nei.extend([padding] * (MAX_NB - len(cur_nei)))
                cur_x.append(node_x.wid)

            cur_x = create_var(torch.LongTensor(cur_x))
            cur_x = self.embedding(cur_x)
            cur_h_nei = torch.stack(cur_h_nei, dim=0).view(-1, MAX_NB, self.hidden_size)
            new_h = GRU(cur_x, cur_h_nei, self.W_z, self.W_r, self.U_r, self.W_h)

            cur_o_nei = torch.stack(cur_o_nei, dim=0).view(-1, MAX_NB, self.hidden_size)
            cur_o = cur_o_nei.sum(dim=1)

            pred_target, pred_list = [], []
            pred_mask_rows, rr_rows = [], []
            stop_target = []

            for i, item in enumerate(prop_list):
                node_x, node_y, direction = item
                x, y = node_x.idx, node_y.idx
                sample_idx = batch_list[i]

                h[(x, y)] = new_h[i]
                node_y.neighbors.append(node_x)

                if direction == 1:
                    pred_target.append(node_y.wid)
                    pred_list.append(i)
                    pred_mask_rows.append(
                        self._build_mask_from_remain(
                            remain_frag_batch[sample_idx], force_keep_wid=node_y.wid
                        )
                    )
                    rr_rows.append(self._ring_ring_penalty_row(node_x.wid, ring_cache))

                    if remain_frag_batch[sample_idx] is not None:
                        if (
                            node_y.wid not in remain_frag_batch[sample_idx]
                            or remain_frag_batch[sample_idx][node_y.wid] <= 0
                        ):
                            raise ValueError(
                                "frag_batch does not contain wid=%s for sample %d"
                                % (node_y.wid, sample_idx)
                            )
                        remain_frag_batch[sample_idx][node_y.wid] -= 1

                stop_target.append(direction)

            cur_batch = create_var(torch.LongTensor(batch_list))
            stop_hidden = torch.cat([cur_x, cur_o], dim=1)
            stop_hiddens.append(stop_hidden)
            stop_contexts.append(cur_batch)
            stop_targets.extend(stop_target)

            if len(pred_list) > 0:
                pred_batch_list = [batch_list[i] for i in pred_list]
                pred_contexts.append(create_var(torch.LongTensor(pred_batch_list)))
                cur_pred = create_var(torch.LongTensor(pred_list))
                pred_hiddens.append(new_h.index_select(0, cur_pred))
                pred_targets.extend(pred_target)
                pred_masks.append(torch.stack(pred_mask_rows, dim=0))
                rr_penalty_masks.append(torch.stack(rr_rows, dim=0))

        # Last stop at root.
        cur_x, cur_o_nei = [], []
        for mol_tree in mol_batch:
            node_x = mol_tree.nodes[0]
            cur_x.append(node_x.wid)
            cur_nei = [h[(node_y.idx, node_x.idx)] for node_y in node_x.neighbors]
            cur_o_nei.extend(cur_nei)
            cur_o_nei.extend([padding] * (MAX_NB - len(cur_nei)))

        cur_x = create_var(torch.LongTensor(cur_x))
        cur_x = self.embedding(cur_x)
        cur_o_nei = torch.stack(cur_o_nei, dim=0).view(-1, MAX_NB, self.hidden_size)
        cur_o = cur_o_nei.sum(dim=1)
        stop_hidden = torch.cat([cur_x, cur_o], dim=1)
        stop_hiddens.append(stop_hidden)
        stop_contexts.append(create_var(torch.LongTensor(range(batch_size))))
        stop_targets.extend([0] * len(mol_batch))

        pred_contexts = torch.cat(pred_contexts, dim=0)
        pred_hiddens = torch.cat(pred_hiddens, dim=0)
        pred_masks = torch.cat(pred_masks, dim=0)
        rr_penalty_masks = torch.cat(rr_penalty_masks, dim=0)

        pred_scores = self.aggregate(pred_hiddens, pred_contexts, x_tree_vecs, "word")
        pred_scores = pred_scores + pred_masks + rr_penalty_masks
        pred_targets = create_var(torch.LongTensor(pred_targets))
        pred_loss = self.pred_loss(pred_scores, pred_targets) / len(mol_batch)
        _, preds = torch.max(pred_scores, dim=1)
        pred_acc = torch.eq(preds, pred_targets).float().sum() / pred_targets.nelement()

        stop_contexts = torch.cat(stop_contexts, dim=0)
        stop_hiddens = torch.cat(stop_hiddens, dim=0)
        stop_hiddens = F.relu(self.U_i(stop_hiddens))
        stop_scores = self.aggregate(stop_hiddens, stop_contexts, x_tree_vecs, "stop").squeeze(-1)
        stop_targets = create_var(torch.Tensor(stop_targets))
        stop_loss = self.stop_loss(stop_scores, stop_targets) / len(mol_batch)
        stops = torch.ge(stop_scores, 0).float()
        stop_acc = torch.eq(stops, stop_targets).float().sum() / stop_targets.nelement()

        return pred_loss, stop_loss, pred_acc.item(), stop_acc.item()

    # ------------------------------------------------------------------
    # Inference: constrained tree beam search
    # ------------------------------------------------------------------
    def decode(
        self,
        x_tree_vecs,
        frag_batch,
        prob_decode=False,
        max_decode_len=MAX_DECODE_LEN,
        beam_size=5,
        word_top_k=None,
    ):
        """Generate a fragment tree that uses *exactly* ``frag_batch``.

        This implementation fixes the training/inference mismatch in the
        previous decoder.  The old code forced ``backtrack=False`` whenever
        fragments remained, so every partial tree was biased toward a long
        chain and the learned topology/stop head was ignored until the end.

        Here, at every decoder state, both actions are considered:
            1. expand the current node with one remaining fragment;
            2. stop the current node and backtrack to its parent.

        A small beam keeps alternative fragment-tree hypotheses alive.  This
        is important because an early locally valid attachment can make the
        remaining fragment multiset impossible to place later.
        """
        assert x_tree_vecs.size(0) == 1

        remain0 = self._normalize_frag_item(frag_batch)
        if remain0 is None or sum(remain0.values()) <= 0:
            return None, []

        beam_size = max(1, int(beam_size))
        n_fragments = int(sum(remain0.values()))
        if word_top_k is None:
            # Keep enough alternatives for chemistry-aware local feasibility
            # filtering, without enumerating the complete vocabulary per state.
            word_top_k = max(5, beam_size * 3)
        word_top_k = max(1, int(word_top_k))
        max_decode_len = max(int(max_decode_len), 2 * n_fragments + 2)

        device = x_tree_vecs.device
        contexts = torch.zeros(1, dtype=torch.long, device=device)
        zero_pad = torch.zeros(1, 1, self.hidden_size, device=device)
        init_hiddens = torch.zeros(1, self.hidden_size, device=device)

        def clone_nodes(nodes):
            """Clone only the mutable decoding state; RDKit mols are rebuilt
            from fragment SMILES to avoid shared-neighbor side effects between
            beam hypotheses.
            """
            out = []
            for old in nodes:
                node = MolTreeNode(old.smiles)
                node.wid = int(old.wid)
                node.idx = int(old.idx)
                node.nid = getattr(old, "nid", node.idx + 1)
                node.is_special_leaf = bool(
                    getattr(old, "is_special_leaf", is_special_leaf_fragment(node.mol))
                )
                node.is_leaf = bool(getattr(old, "is_leaf", False))
                out.append(node)
            for old, node in zip(nodes, out):
                node.neighbors = [out[int(nei.idx)] for nei in old.neighbors]
            return out

        def state_copy(state):
            return {
                "nodes": clone_nodes(state["nodes"]),
                "stack": list(state["stack"]),
                "remain": dict(state["remain"]),
                "h": dict(state["h"]),
                "logp": float(state["logp"]),
            }

        def available_wids(remain):
            return [int(wid) for wid, cnt in remain.items() if int(cnt) > 0]

        def has_remaining(remain):
            return any(int(cnt) > 0 for cnt in remain.values())

        def ordered_wids(scores):
            if prob_decode:
                probs = F.softmax(scores, dim=1).squeeze(0)
                valid = torch.nonzero(probs > 0, as_tuple=False).view(-1)
                if valid.numel() == 0:
                    return []
                # Sampling without replacement retains stochastic generation
                # but still gives an ordered candidate list.
                valid_probs = probs.index_select(0, valid)
                valid_probs = valid_probs / valid_probs.sum().clamp_min(1e-12)
                sampled = torch.multinomial(valid_probs, valid.numel(), replacement=False)
                return valid.index_select(0, sampled).tolist()
            return torch.argsort(scores, dim=1, descending=True).view(-1).tolist()

        def make_node(wid, idx):
            node = MolTreeNode(self._vocab_smiles(int(wid)))
            node.wid = int(wid)
            node.idx = int(idx)
            node.nid = int(idx) + 1
            node.is_special_leaf = bool(is_special_leaf_fragment(node.mol))
            node.is_leaf = False
            return node

        def may_expand(node, stack):
            """Special functional-group fragments may be terminal only.

            A special fragment can be used as the root of a two-node tree,
            where its single child is its only neighbor.  After that first
            child has returned, it cannot spawn another child.
            """
            if not bool(getattr(node, "is_special_leaf", False)):
                return True
            if len(stack) == 1 and len(node.neighbors) == 0:
                return True
            return False

        # -------------------------------
        # Root hypotheses
        # -------------------------------
        root_score = self.aggregate(init_hiddens, contexts, x_tree_vecs, "word")
        root_mask = torch.full_like(root_score, -1.0e10)
        for wid in available_wids(remain0):
            root_mask[0, wid] = 0.0
        root_score = root_score + root_mask
        root_log_probs = F.log_softmax(root_score, dim=1).squeeze(0)

        root_order = ordered_wids(root_score)
        valid_root_order = [
            int(wid) for wid in root_order if int(wid) in remain0 and int(remain0[int(wid)]) > 0
        ]

        # Prefer a non-terminal functional fragment as root for multi-fragment
        # trees.  This avoids selecting a nitro/azide leaf as the central node.
        if n_fragments > 2:
            non_special = [
                wid
                for wid in valid_root_order
                if not is_special_leaf_fragment(MolTreeNode(self._vocab_smiles(wid)).mol)
            ]
            if non_special:
                valid_root_order = non_special + [
                    wid for wid in valid_root_order if wid not in non_special
                ]

        beam = []
        for wid in valid_root_order[:beam_size]:
            root = make_node(wid, 0)
            remain = dict(remain0)
            remain[wid] -= 1
            beam.append(
                {
                    "nodes": [root],
                    "stack": [0],
                    "remain": remain,
                    "h": {},
                    "logp": float(root_log_probs[wid].item()),
                }
            )

        if not beam:
            return None, []

        completed = []
        ring_cache = {}

        # -------------------------------
        # Beam expansion
        # -------------------------------
        for _ in range(max_decode_len):
            next_beam = []

            for state in beam:
                nodes = state["nodes"]
                stack = state["stack"]
                remain = state["remain"]
                h = state["h"]

                if not stack:
                    continue

                node_x = nodes[stack[-1]]
                child_to_parent_messages = [
                    h[(nei.idx, node_x.idx)]
                    for nei in node_x.neighbors
                    if (nei.idx, node_x.idx) in h
                ]
                if child_to_parent_messages:
                    cur_h_nei = torch.stack(child_to_parent_messages, dim=0).view(
                        1, -1, self.hidden_size
                    )
                else:
                    cur_h_nei = zero_pad

                cur_x = self.embedding(torch.tensor([node_x.wid], dtype=torch.long, device=device))
                cur_h = cur_h_nei.sum(dim=1)
                stop_hidden = F.relu(self.U_i(torch.cat([cur_x, cur_h], dim=1)))
                stop_score = self.aggregate(stop_hidden, contexts, x_tree_vecs, "stop").view(-1)[0]
                expand_logp = F.logsigmoid(stop_score)
                backtrack_logp = F.logsigmoid(-stop_score)

                rem_exists = has_remaining(remain)

                # Action A: close the root only after every fragment has been used.
                if not rem_exists and len(stack) == 1:
                    finished = state_copy(state)
                    finished["logp"] += float(backtrack_logp.item())
                    completed.append(finished)
                    continue

                # Action B: backtrack.  Crucially, this is allowed even when
                # fragments remain, unlike the previous chain-forcing decoder.
                if len(stack) > 1:
                    back_state = state_copy(state)
                    back_nodes = back_state["nodes"]
                    back_stack = back_state["stack"]
                    back_h = back_state["h"]
                    child = back_nodes[back_stack[-1]]
                    parent = back_nodes[back_stack[-2]]

                    child_nei_messages = [
                        back_h[(nei.idx, child.idx)]
                        for nei in child.neighbors
                        if nei.idx != parent.idx and (nei.idx, child.idx) in back_h
                    ]
                    if child_nei_messages:
                        child_h_nei = torch.stack(child_nei_messages, dim=0).view(
                            1, -1, self.hidden_size
                        )
                    else:
                        child_h_nei = zero_pad

                    child_x = self.embedding(
                        torch.tensor([child.wid], dtype=torch.long, device=device)
                    )
                    child_new_h = GRU(child_x, child_h_nei, self.W_z, self.W_r, self.U_r, self.W_h)
                    back_h[(child.idx, parent.idx)] = child_new_h[0]
                    if all(nei.idx != child.idx for nei in parent.neighbors):
                        parent.neighbors.append(child)
                    back_stack.pop()
                    back_state["logp"] += float(backtrack_logp.item())
                    next_beam.append(back_state)

                # Action C: expand the current node with a remaining fragment.
                # The root must expand while fragments remain; non-root nodes
                # may choose either expansion or backtracking.
                if rem_exists and may_expand(node_x, stack):
                    new_h = GRU(cur_x, cur_h_nei, self.W_z, self.W_r, self.U_r, self.W_h)
                    pred_score = self.aggregate(new_h, contexts, x_tree_vecs, "word")
                    pred_mask = torch.full_like(pred_score, -1.0e10)
                    for wid in available_wids(remain):
                        pred_mask[0, wid] = 0.0
                    ring_penalty = self._ring_ring_penalty_row(node_x.wid, ring_cache).to(
                        pred_score.device
                    )
                    pred_score = pred_score + pred_mask + ring_penalty.view(1, -1)
                    pred_log_probs = F.log_softmax(pred_score, dim=1).squeeze(0)

                    valid_children = []
                    for wid in ordered_wids(pred_score):
                        wid = int(wid)
                        if remain.get(wid, 0) <= 0:
                            continue
                        candidate = make_node(wid, len(nodes))
                        if can_assemble_single_bond(node_x, candidate):
                            valid_children.append((wid, candidate))
                        if len(valid_children) >= word_top_k:
                            break

                    for wid, candidate in valid_children:
                        exp_state = state_copy(state)
                        exp_nodes = exp_state["nodes"]
                        exp_stack = exp_state["stack"]
                        exp_h = exp_state["h"]
                        parent = exp_nodes[exp_stack[-1]]

                        child = make_node(wid, len(exp_nodes))
                        child.neighbors.append(parent)
                        exp_nodes.append(child)
                        exp_stack.append(child.idx)
                        exp_h[(parent.idx, child.idx)] = new_h[0]
                        exp_state["remain"][wid] -= 1
                        exp_state["logp"] += float(expand_logp.item() + pred_log_probs[wid].item())
                        next_beam.append(exp_state)

            if not next_beam:
                break

            next_beam.sort(key=lambda s: s["logp"], reverse=True)
            beam = next_beam[:beam_size]

        if not completed:
            return None, []

        completed.sort(key=lambda s: s["logp"], reverse=True)
        best = completed[0]
        best_nodes = best["nodes"]
        if not best_nodes:
            return None, []

        # At completion all tree edges must be represented bidirectionally.
        for i, node in enumerate(best_nodes):
            node.idx = i
            node.nid = i + 1
            node.is_special_leaf = bool(is_special_leaf_fragment(node.mol))
            node.is_leaf = len(node.neighbors) <= 1
            if node.is_special_leaf and len(node.neighbors) > 1:
                # This should be impossible under ``may_expand``.  Guarding it
                # here prevents invalid special-leaf trees from reaching atom
                # assembly if a future rule changes the decoder behavior.
                return None, []

        return best_nodes[0], best_nodes


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def dfs(stack, x, fa_idx):
    for y in x.neighbors:
        if y.idx == fa_idx:
            continue
        stack.append((x, y, 1))
        dfs(stack, y, x.idx)
        stack.append((y, x, 0))


def can_assemble_single_bond(node_x, node_y):
    """Return whether two fragments have at least one valid single-bond mode.

    The function is used only for local feasibility pruning during tree search.
    It restores both atom-map labels and leaf flags afterwards, so checking one
    beam candidate cannot mutate later hypotheses.
    """
    if node_x is None or node_y is None or node_x.mol is None or node_y.mol is None:
        return False
    if is_special_leaf_fragment(node_x.mol):
        return False

    old_x_nid = getattr(node_x, "nid", None)
    old_y_nid = getattr(node_y, "nid", None)
    old_x_leaf = getattr(node_x, "is_leaf", None)
    old_y_leaf = getattr(node_y, "is_leaf", None)
    old_x_maps = [atom.GetAtomMapNum() for atom in node_x.mol.GetAtoms()]
    old_y_maps = [atom.GetAtomMapNum() for atom in node_y.mol.GetAtoms()]

    try:
        node_x.nid = 1
        node_x.is_leaf = False
        set_atommap(node_x.mol, node_x.nid)
        node_y.nid = 2
        node_y.is_leaf = True
        set_atommap(node_y.mol, 0)
        cands, _ = enum_assemble(node_x, [node_y], [], [])
        cands, _, _ = filter_assembly_candidates(cands)
        return len(cands) > 0
    except Exception:
        return False
    finally:
        if old_x_nid is not None:
            node_x.nid = old_x_nid
        if old_y_nid is not None:
            node_y.nid = old_y_nid
        if old_x_leaf is not None:
            node_x.is_leaf = old_x_leaf
        if old_y_leaf is not None:
            node_y.is_leaf = old_y_leaf
        for atom, amap in zip(node_x.mol.GetAtoms(), old_x_maps):
            atom.SetAtomMapNum(int(amap))
        for atom, amap in zip(node_y.mol.GetAtoms(), old_y_maps):
            atom.SetAtomMapNum(int(amap))
