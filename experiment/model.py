import torch
import torch.nn as nn
import torch.nn.functional as F
import torchcde


# VAR model for baseline comparison
class VAR(nn.Module):
    def __init__(self, window_size : int):
        super().__init__()
        self.linear = nn.Linear(window_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # normalize input
        x = x / 1e4

        # model forward
        x = x.permute(0, 2, 1)  # (bs, n, t)
        x : torch.Tensor = self.linear(x).squeeze(-1)

        # denormalize output
        x = x * 1e4
        return x


class Func(nn.Module):
    def __init__(self, d: int, adj: torch.Tensor, input_channels=1):
        super().__init__()
        self.d = d
        self.adj = adj
        self.input_channels = input_channels

        self.w_z = nn.Sequential(
            nn.Linear(d, 64),
            nn.ReLU(),
            nn.Linear(64, d),
        )

        self.w_trans = nn.Linear(2 * d, d)
        self.w_recov = nn.Linear(d, d)

        self.w_h = nn.Linear(d, d)

        self.w_1 = nn.Linear(d, d)
        self.w_2 = nn.Linear(d, d)
        self.w_3 = nn.Linear(adj.shape[0], adj.shape[1])


    def forward(self, hidden_state: torch.Tensor, adj_similarity : torch.Tensor) -> torch.Tensor:
        """
        hidden_state: (bs, n, 5*d)
        """
        h, z, s, i, r = torch.split(hidden_state, self.d, dim=-1)  # each (bs, n, d)

        phi_z : torch.Tensor = self.w_z(z)  # (bs, n, d)

        # Compute e
        mat_1 : torch.Tensor = F.tanh(self.w_1(h))  # (bs, n, d)
        mat_2 : torch.Tensor = F.tanh(self.w_2(h))  # (bs, n, d)
        adj_tmp = F.relu(F.tanh(mat_1 @ mat_2.transpose(-1, -2) - mat_2 @ mat_1.transpose(-1, -2)))  # (bs, n, n)
        m = F.relu(self.w_3(adj_tmp))  # (bs, n, n)
        e = m * adj_tmp + (1.0 - m) * self.adj.to(hidden_state.device)  # (bs, n, n)
        e = self.adj.to(hidden_state.device)
        deg = torch.sum(e, dim=-1)
        diag = 1.0 / torch.sqrt(deg + 1e-6)  # (bs, n)
        diag = torch.diag_embed(diag)  # (bs, n, n)
        e = diag @ e @ diag  # (bs, n, n)

        # Compute interaction terms
        i_adj : torch.Tensor = e @ i  # (bs, n, d)
        phi_s : torch.Tensor = -self.w_trans(torch.cat([s, i_adj], dim=-1))  # (bs, n, d)
        phi_i : torch.Tensor = self.w_trans(torch.cat([s, i_adj], dim=-1)) - self.w_recov(i)  # (bs, n, d)
        phi_r : torch.Tensor = self.w_recov(i)  # (bs, n, d)
        phi_h : torch.Tensor = F.relu(adj_similarity @ self.w_h(h)) + h  # (bs, n, d)

        # Derivatives
        dh_dq = phi_h * phi_z  # (bs, n, d)
        dz_dq = phi_z          # (bs, n, d)
        ds_dq = phi_s * phi_z  # (bs, n, d)
        di_dq = phi_i * phi_z  # (bs, n, d)
        dr_dq = phi_r * phi_z  # (bs, n, d)

        output = torch.cat([dh_dq, dz_dq, ds_dq, di_dq, dr_dq], dim=-1)  # (bs, n, 5d)
        return output


def manual_cdeint_rk4(X : torchcde.CubicSpline, func : nn.Module, adj_similarity : torch.Tensor, z0 : torch.Tensor, t_span: torch.Tensor) -> torch.Tensor:
    """
    func: nn.Module
    z0: (bs, n, hidden_dim)
    t_span: (T,)
    """
    bs, n, hidden_dim = z0.shape
    T = t_span.size(0)

    hidden_traj = torch.zeros(bs, T, n, hidden_dim, device=z0.device, dtype=z0.dtype)
    z = z0
    hidden_traj[:, 0] = z0

    for i in range(1, T):
        dt = t_span[i] - t_span[i-1]
        t_prev = t_span[i-1]
        dx1 = X.derivative(t_prev)
        k1 = func(z, adj_similarity) * dx1
        dx2 = X.derivative(t_prev + dt/2)
        k2 = func(z + dt/2 * k1, adj_similarity) * dx2
        k3 = func(z + dt/2 * k2, adj_similarity) * dx2
        dx4 = X.derivative(t_prev + dt)
        k4 = func(z + dt * k3, adj_similarity) * dx4
        z = z + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        hidden_traj[:, i] = z

    return hidden_traj


class EARTHModel(nn.Module):
    def __init__(self, d: int, adj: torch.Tensor):
        super().__init__()
        self.d = d
        self.init_h0 = nn.Linear(1, d)
        self.init_z0 = nn.Linear(1, d)
        self.init_s0 = nn.Linear(1, d)
        self.init_i0 = nn.Linear(1, d)
        self.init_r0 = nn.Linear(1, d)
        self.func = Func(d, adj, input_channels=1)
        self.adj = adj

        self.s_attn = nn.MultiheadAttention(embed_dim=d, num_heads=4, batch_first=True)
        self.i_attn = nn.MultiheadAttention(embed_dim=d, num_heads=4, batch_first=True)
        self.r_attn = nn.MultiheadAttention(embed_dim=d, num_heads=4, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(4 * d, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (bs, t, n) input time series
        """
        # Normalize input
        x = x / 1e4

        # Build interpolation Q from X
        bs, t, n = x.shape
        t_span = torch.linspace(0, t - 1, t, device=x.device)
        coeffs = torchcde.natural_cubic_spline_coeffs(x.permute(0, 2, 1).unsqueeze(-1), t_span)
        q = torchcde.CubicSpline(coeffs, t_span)

        # Compute adjacency similarity matrix
        # Still Euclidean distance based similarity for now
        adj_similarity = torch.zeros((bs, n, n), device=x.device, dtype=x.dtype)
        for b in range(bs):
            xb = x[b]  # (T, n)
            diff = xb.unsqueeze(2) - xb.unsqueeze(1)      # (T, n, n)
            dist = torch.norm(diff, dim=0)                # (n, n)
            sim = torch.exp(-dist)                        # (n, n)
            sim.fill_diagonal_(1.0)
            topk_val, topk_idx = torch.topk(sim, k=5, dim=-1)
            mask = torch.zeros_like(sim)
            mask.scatter_(1, topk_idx, 1.0)
            sim = sim * mask
            sim = torch.maximum(sim, sim.t())
            deg = sim.sum(dim=-1)
            deg = 1.0 / torch.sqrt(deg + 1e-6)
            deg = torch.diag(deg)
            sim = deg @ sim @ deg
            adj_similarity[b] = sim + self.adj.to(x.device)

        # H, Z, S, I, R at time 0
        q0 = q.evaluate(t_span[0])  # (bs, n, 1)
        h0 = self.init_h0(q0)       # (bs, n, d)
        z0 = self.init_z0(q0)       # (bs, n, d)
        s0 = self.init_s0(q0)       # (bs, n, d)
        i0 = self.init_i0(q0)       # (bs, n, d)
        r0 = self.init_r0(q0)       # (bs, n, d)

        # CDE integration
        hidden_state_0 = torch.cat([h0, z0, s0, i0, r0], dim=-1)  # (bs, n, 5d)
        # hidden_state_traj = torchcde.cdeint(X=q, func=self.func, z0=hidden_state_0, t=t_span)  # (bs, t, n, 5d)
        hidden_state_traj = manual_cdeint_rk4(q, self.func, adj_similarity, hidden_state_0, t_span)  # (bs, t, n, 5d)

        # Attention fusion at time T
        hidden_state_last = hidden_state_traj[:, -1, :, :]  # (bs, n, 5d)
        h_T, z_T, s_T, i_T, r_T = torch.split(hidden_state_last, self.d, dim=-1)  # each (bs, n, d)
        s_fused, _ = self.s_attn(query=z_T, key=s_T, value=s_T)  # (bs, n, d)
        i_fused, _ = self.i_attn(query=z_T, key=i_T, value=i_T)  # (bs, n, d)
        r_fused, _ = self.r_attn(query=z_T, key=r_T, value=r_T)  # (bs, n, d)
        fused = torch.cat([z_T, s_fused, i_fused, r_fused], dim=-1)  # (bs, n, 4d)

        # Forecasting head
        y = self.head(fused).squeeze(-1)  # (bs, n)

        # Denormalize output
        y = y * 1e4
        return y


class RMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(self.mse(y_pred, y_true) + 1e-8)


class PTELoss(nn.Module):
    def __init__(self, threshold: float = 100):
        super().__init__()
        self.threshold = threshold

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        mask = (y_true >= self.threshold).float()
        abs_error = torch.abs(y_pred - y_true) * mask
        loss_per_var = abs_error.sum(dim=0) / (mask.sum(dim=0) + 1e-8)
        return loss_per_var.mean()