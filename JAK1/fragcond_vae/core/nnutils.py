import torch

_DEFAULT_DEVICE = torch.device("cpu")


def set_default_device(device):
    global _DEFAULT_DEVICE
    _DEFAULT_DEVICE = torch.device(device)


def create_var(tensor, requires_grad=None, device=None):
    tensor = tensor.to(_DEFAULT_DEVICE if device is None else device)
    if requires_grad is not None:
        tensor.requires_grad_(requires_grad)
    return tensor


def index_select_ND(source, dim, index):
    shape = index.size() + source.size()[1:]
    return source.index_select(dim, index.view(-1)).view(shape)


def GRU(x, h_nei, W_z, W_r, U_r, W_h):
    """Aggregate incoming tree messages with per-neighbor reset gates."""
    sum_h = h_nei.sum(dim=1)
    z = torch.sigmoid(W_z(torch.cat([x, sum_h], dim=1)))
    r = torch.sigmoid(W_r(x).view(-1, 1, x.size(-1)) + U_r(h_nei))
    h_input = torch.cat([x, (r * h_nei).sum(dim=1)], dim=1)
    return (1.0 - z) * sum_h + z * torch.tanh(W_h(h_input))
