import torch
import torch.nn.functional as F


def entropic_ot_cost(
    z_f: torch.Tensor,          # [N_L,D]
    z_o: torch.Tensor,          # [N_O,D]
    anchor_embs: torch.Tensor,  # [M,D]
    eps: float = 0.05,
    n_iters: int = 30,
) -> torch.Tensor:
    """Entropic OT cost between lesion and OCT nodes via anchor-conditional cost."""
    if z_f.numel() == 0 or z_o.numel() == 0:
        return torch.tensor(0.0, device=anchor_embs.device)

    device = z_f.device
    anchors = F.normalize(anchor_embs.to(device), p=2, dim=-1)
    zf = F.normalize(z_f, p=2, dim=-1)
    zo = F.normalize(z_o, p=2, dim=-1)

    sf = zf @ anchors.t()
    so = zo @ anchors.t()
    zf_tilde = sf @ anchors
    zo_tilde = so @ anchors

    sim_img = zf @ zo.t()
    sim_anchor = zf_tilde @ zo_tilde.t()
    C = 1.0 - sim_img * sim_anchor  # [N_L,N_O]

    N_L, N_O = C.shape
    a = torch.full((N_L,), 1.0 / N_L, device=device)
    b = torch.full((N_O,), 1.0 / N_O, device=device)

    K = torch.exp(-C / eps)
    u = torch.ones_like(a)
    v = torch.ones_like(b)

    for _ in range(n_iters):
        u = a / (K @ v)
        v = b / (K.t() @ u + 1e-8)

    P = torch.diag(u) @ K @ torch.diag(v)
    return (C * P).sum()
