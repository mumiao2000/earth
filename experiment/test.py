import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

########################################
# 动态传播图模块（简化 GLTG 版）
########################################
class DynamicGraph(nn.Module):
    def __init__(self, n_nodes, hidden_dim):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, H):
        # H: [N, d]
        M1 = torch.tanh(self.W1(H))
        M2 = torch.tanh(self.W2(H))
        A_dyn = torch.sigmoid(torch.tanh(M1 @ M2.T - M2 @ M1.T))
        return A_dyn


########################################
# SIR-inspired Neural ODE Function
########################################
class SIR_ODEFunc(nn.Module):
    def __init__(self, hidden_dim, n_nodes):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_nodes = n_nodes

        self.W_trans = nn.Linear(2 * hidden_dim, hidden_dim, bias=False)
        self.W_recov = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, t, states, A):
        # states = (S, I, R), each [N, d]
        S, I, R = states

        # 邻居感染项
        neigh_I = A @ I  # [N, d]

        SI = torch.cat([S, neigh_I], dim=-1)

        dS = - self.W_trans(SI)
        dI = self.W_trans(SI) - self.W_recov(I)
        dR = self.W_recov(I)

        return dS, dI, dR


########################################
# EARTH 主模型（核心复现版）
########################################
class EARTHCore(nn.Module):
    def __init__(self, n_nodes, input_dim, hidden_dim):
        super().__init__()

        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim

        # 初始状态编码
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # 全局趋势表示
        self.global_encoder = nn.Linear(input_dim, hidden_dim)

        # 动态图
        self.dynamic_graph = DynamicGraph(n_nodes, hidden_dim)

        # SIR Neural ODE
        self.ode_func = SIR_ODEFunc(hidden_dim, n_nodes)

        # 预测头
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, A_static, t_span):
        """
        x: [N, T, input_dim]  输入时间序列
        A_static: [N, N]      静态邻接矩阵
        t_span: 1D tensor    连续时间区间
        """

        # 使用最后一个时间步初始化
        x0 = x[:, -1, :]  # [N, input_dim]

        S0 = self.encoder(x0)
        I0 = self.encoder(x0)
        R0 = self.encoder(x0)

        # 全局趋势
        H0 = self.global_encoder(x0)

        # 构建动态传播图
        A_dyn = self.dynamic_graph(H0)
        A = 0.5 * A_static + 0.5 * A_dyn

        # ODE 求解
        def ode_wrapper(t, y):
            S, I, R = y
            return self.ode_func(t, (S, I, R), A)

        # odeint returns a tuple of state tensors (each with time dim),
        # so extract the last time step from each state tensor
        states_all = odeint(ode_wrapper, (S0, I0, R0), t_span)
        S_all, I_all, R_all = states_all
        S_T, I_T, R_T = S_all[-1], I_all[-1], R_all[-1]

        # 融合并预测
        F = torch.cat([S_T, I_T, R_T], dim=-1)
        y_hat = self.predictor(F).squeeze(-1)

        return y_hat

N = 10        # 区域数
T = 12        # 历史窗口
input_dim = 1
hidden_dim = 32

x = torch.randn(N, T, input_dim)
A_static = torch.eye(N)
t_span = torch.linspace(0, 1, 10)

model = EARTHCore(N, input_dim, hidden_dim)
y_hat = model(x, A_static, t_span)

print(y_hat.cpu().detach().numpy())  # [N]
