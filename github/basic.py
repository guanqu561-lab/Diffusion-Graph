
# -*- coding: utf-8 -*-

from __future__ import division
import math
import torch
from torch import nn
import torch.nn.functional as F


class Mish(nn.Module):
    def forward(self, x): return x * torch.tanh(F.softplus(x))


def _act(name: str):
    name = (name or "silu").lower()
    if name == "mish":            return Mish()
    if name in ("silu", "swish"): return nn.SiLU()
    if name == "gelu":            return nn.GELU()
    return nn.ReLU()


# ============================================================
# D_GCN (共享骨干最小原子)
# ============================================================
class D_GCN(nn.Module):
    def __init__(self, in_channels, out_channels, orders,
                 activation='silu', dropout=0.10, use_ln=True):
        super().__init__()
        self.orders = int(orders)
        self.num_matrices = 2 * self.orders + 1
        self.Theta = nn.Parameter(torch.empty(in_channels * self.num_matrices, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.use_ln = bool(use_ln)
        self.ln = nn.LayerNorm(out_channels) if self.use_ln else nn.Identity()
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        self.act = _act(activation)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.Theta, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.Theta)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    @staticmethod
    def _concat(x, x_):
        return torch.cat([x, x_.unsqueeze(0)], dim=0)

    def forward(self, X, A_q, A_h):
        B, N, C = X.shape
        x0 = X
        x = x0.unsqueeze(0)

        x1 = torch.einsum('nm,bmc->bnc', A_q, x0)
        x = self._concat(x, x1)
        for _ in range(2, self.orders + 1):
            x2 = torch.einsum('nm,bmc->bnc', A_q, x1)
            x = self._concat(x, x2);
            x1 = x2

        x1h = torch.einsum('nm,bmc->bnc', A_h, x0)
        x = self._concat(x, x1h)
        for _ in range(2, self.orders + 1):
            x2h = torch.einsum('nm,bmc->bnc', A_h, x1h)
            x = self._concat(x, x2h);
            x1h = x2h

        x = x.permute(1, 2, 0, 3).contiguous().view(B, N, self.num_matrices * C)
        out = torch.matmul(x, self.Theta) + self.bias
        return self.dropout(self.act(self.ln(out)))


# ============================================================
# 注意力模块
# ============================================================
class PhysAttn(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = self.d_head ** -0.5
        self.q, self.k, self.v = nn.Linear(d_model, d_model, bias=False), nn.Linear(d_model, d_model,
                                                                                    bias=False), nn.Linear(d_model,
                                                                                                           d_model,
                                                                                                           bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, phys_bias):
        B, N, d = x.shape;
        H = self.num_heads
        Q, K, V = self.q(x).view(B, N, H, self.d_head).transpose(1, 2), self.k(x).view(B, N, H, self.d_head).transpose(
            1, 2), self.v(x).view(B, N, H, self.d_head).transpose(1, 2)
        attn = (Q @ K.transpose(-2, -1)) * self.scale
        if phys_bias is not None: attn = attn + phys_bias.unsqueeze(0).unsqueeze(0)
        attn = self.drop(torch.softmax(attn, dim=-1))
        return self.ln(x + self.out((attn @ V).transpose(1, 2).contiguous().view(B, N, d)))


class CrossAttn(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = self.d_head ** -0.5
        self.q, self.k, self.v = nn.Linear(d_model, d_model, bias=False), nn.Linear(d_model, d_model,
                                                                                    bias=False), nn.Linear(d_model,
                                                                                                           d_model,
                                                                                                           bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_loc, x_nwp):
        B, N, d = x_loc.shape;
        H = self.num_heads
        Q, K, V = self.q(x_loc).view(B, N, H, self.d_head).transpose(1, 2), self.k(x_nwp).view(B, N, H,
                                                                                               self.d_head).transpose(1,
                                                                                                                      2), self.v(
            x_nwp).view(B, N, H, self.d_head).transpose(1, 2)
        attn = self.drop(torch.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1))
        return self.ln(x_loc + self.out((attn @ V).transpose(1, 2).contiguous().view(B, N, d)))


class EnsembleAttentionShortcut(nn.Module):
    def __init__(self, in_channels, out_channels=64):
        super().__init__()
        self.attention_net = nn.Sequential(nn.Linear(in_channels, in_channels * 2), nn.SiLU(),
                                           nn.Linear(in_channels * 2, in_channels), nn.Sigmoid())
        self.project = nn.Sequential(nn.Linear(in_channels, out_channels), nn.SiLU(), nn.LayerNorm(out_channels))

    def forward(self, x):
        att = self.attention_net(x)
        return self.project(x * att), att


class ExtremeGate(nn.Module):
    def __init__(self, d_model, reduction=8):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(d_model, d_model // reduction), nn.SiLU(),
                                  nn.Linear(d_model // reduction, d_model), nn.Sigmoid())
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x): return self.ln(x * self.gate(x.mean(dim=1, keepdim=True)))


class EnsembleHeads(nn.Module):
    def __init__(self, in_dim, h, K=8):
        super().__init__()
        self.K = int(K);
        self.h = int(h)
        self.heads = nn.ModuleList([nn.Linear(in_dim, h) for _ in range(K)])
        for k, head in enumerate(self.heads):
            nn.init.xavier_normal_(head.weight, gain=1.0 + 0.1 * k)
            nn.init.zeros_(head.bias)

    def forward(self, h_final):
        outs = [head(h_final) for head in self.heads]
        return torch.stack(outs, dim=1).permute(0, 1, 3, 2).contiguous()



def crps_ensemble_loss(ens_pred, target, w_node=None, w_extreme=None, eps=1e-6):
    """针对降水偏态分布的经验 CRPS 损失"""
    K = ens_pred.shape[1]
    target_e = target.unsqueeze(1)  # (B, 1, h, N)

    # 1. Mean MAE
    mean_mae = torch.abs(ens_pred - target_e).mean(dim=1)

    # 2. Pairwise Difference (离散度)
    pairwise_diff = 0.0
    for i in range(K):
        for j in range(K):
            pairwise_diff += torch.abs(ens_pred[:, i] - ens_pred[:, j])
    expected_pairwise_diff = pairwise_diff / (K * K)

    # 3. CRPS 核心值
    crps = mean_mae - 0.5 * expected_pairwise_diff

    # 4. 权重惩罚
    if w_extreme is not None: crps = crps * w_extreme
    if w_node is not None:    crps = crps * w_node

    return crps.sum() / (w_node.sum() + eps)



class Stage1_IGNNK(nn.Module):
    def __init__(self, h=3, z=352, K=3, dropout=0.12, use_ensemble_heads=False, n_ens=8, num_stations=88):
        super().__init__()
        self.h = int(h);
        self.z = int(z);
        self.use_ens = bool(use_ensemble_heads)

        self.station_bias = nn.Parameter(torch.zeros(num_stations))
        self.station_log_gain = nn.Parameter(torch.zeros(num_stations))

        self.stream_local = nn.Sequential(D_GCN(9, z // 2, K, dropout=dropout),
                                          D_GCN(z // 2, z // 2, K, dropout=dropout))
        self.stream_era5 = nn.Sequential(D_GCN(3, z // 4, K, dropout=dropout),
                                         D_GCN(z // 4, z // 4, K, dropout=dropout))

        head_in = (z // 2) + (z // 4)
        self.head_occ = nn.Sequential(nn.Linear(head_in, head_in // 2), nn.SiLU(), nn.Dropout(dropout),
                                      nn.Linear(head_in // 2, h))

        # 🆕 核心改动：把以前的 head_amt 替换为 alpha 和 beta 双头，与 Stage2 绝对对齐！
        self.head_alpha = nn.Sequential(nn.Linear(head_in, head_in // 2), nn.SiLU(), nn.Dropout(dropout),
                                        nn.Linear(head_in // 2, h))
        self.head_beta = nn.Sequential(nn.Linear(head_in, head_in // 2), nn.SiLU(), nn.Dropout(dropout),
                                       nn.Linear(head_in // 2, h))

        if self.use_ens: self.precip_ens = EnsembleHeads(head_in, h, K=n_ens)

    def forward(self, X, A_q, A_h, node_idx=None):
        Xn = X.permute(0, 2, 1)
        x_loc = torch.cat([Xn[:, :, 0:6], Xn[:, :, 9:12]], dim=-1)
        x_era = Xn[:, :, 6:9]

        h_loc = self.stream_local[1](self.stream_local[0](x_loc, A_q, A_h), A_q, A_h)
        h_era = self.stream_era5[1](self.stream_era5[0](x_era, A_q, A_h), A_q, A_h)
        h_cat = torch.cat([h_loc, h_era], dim=-1)

        occ_logits = self.head_occ(h_cat).permute(0, 2, 1)

        # 🆕 核心改动：输出 alpha 和 beta
        alpha = (F.softplus(self.head_alpha(h_cat)) + 0.1).permute(0, 2, 1)
        beta = (F.softplus(self.head_beta(h_cat)) + 0.1).permute(0, 2, 1)

        if node_idx is not None:
            b = self.station_bias[node_idx].view(1, 1, -1)
            g = F.softplus(self.station_log_gain[node_idx]).view(1, 1, -1) + 0.5
        else:
            b = self.station_bias.view(1, 1, -1)
            g = F.softplus(self.station_log_gain).view(1, 1, -1) + 0.5

        # 物理限幅：只对 alpha 做增益缩放，这跟你的 Stage2 逻辑是一模一样的
        alpha = alpha * g

        # 彻底抛弃 amt_raw，直接输出双参数
        out = {"occ": occ_logits, "alpha": alpha, "beta": beta}
        if self.use_ens: out["precip_ens"] = self.precip_ens(h_cat)
        return out


# ============================================================
# Stage 2: TIGGE Ensemble-Mapping → Factor/Bias Correction
# ============================================================
class EnsembleMappingLayer(nn.Module):

    def __init__(self, in_channels, out_channels, dropout=0.12):
        super().__init__()
        hidden = max(out_channels // 2, 64)
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_channels),
            nn.SiLU(),
            nn.LayerNorm(out_channels),
        )

    def forward(self, x):
        return self.net(x)


class Stage2_IGNNK(nn.Module):

    def __init__(self, h=3, z=352, K=3, n_centers=12, h_past=3, h_future=3,
                 use_aux_channels=True, n_ens=8, dropout=0.12, num_stations=88,
                 ensemble_feature_channels=8):
        super().__init__()
        self.h = int(h)
        self.z = int(z)
        self.n_centers = int(n_centers)
        self.h_past = int(h_past)
        self.h_future = int(h_future)
        self.use_aux = bool(use_aux_channels)
        self.n_ens = int(n_ens)
        self.ensemble_feature_channels = int(ensemble_feature_channels)

        self.station_bias = nn.Parameter(torch.zeros(num_stations))
        self.station_log_gain = nn.Parameter(torch.zeros(num_stations))

        # 压缩后的 NWP 输入通道：8 × h_future，而不是 12 × h_future × 多变量
        self.nwp_in = self.h_future * self.ensemble_feature_channels

        # shortcut 只看降水集成簇：tp_mean / tp_std / tp_max
        self.nwp_tp_in = self.h_future * 3

        self.stream_local = nn.Sequential(
            D_GCN(9, z // 2, K, dropout=dropout),
            D_GCN(z // 2, z // 2, K, dropout=dropout)
        )

        self.ensemble_mapping = EnsembleMappingLayer(
            in_channels=self.nwp_in,
            out_channels=z // 2,
            dropout=dropout,
        )

        self.stream_nwp = nn.Sequential(
            D_GCN(z // 2, z // 2, K, dropout=dropout),
            D_GCN(z // 2, z // 2, K, dropout=dropout)
        )

        self.phys_attn = PhysAttn(d_model=z // 2, num_heads=4, dropout=dropout)
        self.cross_attn = CrossAttn(d_model=z // 2, num_heads=4, dropout=dropout)
        self.nwp_shortcut = EnsembleAttentionShortcut(in_channels=self.nwp_tp_in, out_channels=64)

        self.extreme_gate = ExtremeGate(d_model=z + 64, reduction=8)
        self.fusion_gcn = D_GCN(z, z, K, dropout=dropout)

        head_in = z + 64

        self.head_occ = nn.Sequential(
            nn.Linear(head_in, z // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z // 2, h)
        )

        # 乘法订正因子 log-factor 原始输出
        self.head_log_factor = nn.Sequential(
            nn.Linear(head_in, z // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z // 2, h)
        )

        # 加性偏差 correction bias 原始输出
        self.head_bias_corr = nn.Sequential(
            nn.Linear(head_in, z // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z // 2, h)
        )

        # 保留集合头作为可选诊断/不确定性输出；主训练脚本不依赖它
        self.precip_ens = EnsembleHeads(head_in, h, K=self.n_ens)
        self.temp_ens = EnsembleHeads(head_in, h, K=self.n_ens)

    def forward(self, X, A_q, A_h, phys_bias=None, node_idx=None):
        Xn = X.permute(0, 2, 1)

        # local block: past_obs(H) + past_mask(H) + static(3)
        x_loc = torch.cat([Xn[:, :, 0:6], Xn[:, :, -3:]], dim=-1)

        # compressed ensemble feature block
        nwp_start = self.h_past + self.h_future
        nwp_end = nwp_start + self.nwp_in
        x_nwp_comp = Xn[:, :, nwp_start:nwp_end]

        # first 3*h channels are tp_mean/tp_std/tp_max
        nwp_prec = Xn[:, :, nwp_start:nwp_start + self.nwp_tp_in]

        h_loc = self.stream_local[1](self.stream_local[0](x_loc, A_q, A_h), A_q, A_h)

        h_nwp0 = self.ensemble_mapping(x_nwp_comp)
        h_nwp = self.stream_nwp[1](self.stream_nwp[0](h_nwp0, A_q, A_h), A_q, A_h)

        if phys_bias is not None:
            h_nwp = self.phys_attn(h_nwp, phys_bias)

        h_loc = self.cross_attn(h_loc, h_nwp)

        h_short, ens_att = self.nwp_shortcut(nwp_prec)

        h_cat = torch.cat([h_loc, h_nwp], dim=-1)
        h_fuse = self.fusion_gcn(h_cat, A_q, A_h) + h_cat
        h_final = self.extreme_gate(torch.cat([h_fuse, h_short], dim=-1))

        occ = self.head_occ(h_final).permute(0, 2, 1)
        log_factor = self.head_log_factor(h_final).permute(0, 2, 1)
        bias_corr = self.head_bias_corr(h_final).permute(0, 2, 1)

        # 轻量注入 Stage1 站点校准先验，避免完全浪费 station_bias/gain 迁移
        if node_idx is not None:
            b = self.station_bias[node_idx].view(1, 1, -1)
            g = F.softplus(self.station_log_gain[node_idx]).view(1, 1, -1) + 0.5
        else:
            b = self.station_bias.view(1, 1, -1)
            g = F.softplus(self.station_log_gain).view(1, 1, -1) + 0.5

        log_factor = log_factor + 0.05 * torch.log(torch.clamp(g, min=1e-4))
        bias_corr = bias_corr + 0.05 * b

        precip_ens = self.precip_ens(h_final)
        temp_ens = self.temp_ens(h_final)

        return {
            "occ": occ,
            "log_factor": log_factor,
            "bias_corr": bias_corr,
            "precip_ens": precip_ens,
            "temp_ens": temp_ens,
            "h_final": h_final,
            "ens_att": ens_att,
        }


# ============================================================
# 权重迁移与工具
# ============================================================
def load_stage1_backbone_into_stage2(stage2_model: nn.Module, stage1_ckpt_path: str, verbose: bool = True) -> nn.Module:
    state = torch.load(stage1_ckpt_path, map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state: state = state['state_dict']
    transfer_keys = ('stream_local.', 'station_bias', 'station_log_gain')
    backbone_state = {k: v for k, v in state.items() if any(k.startswith(p) for p in transfer_keys)}
    missing, unexpected = stage2_model.load_state_dict(backbone_state, strict=False)
    if verbose: print(f"[STAGE2] ✅ 已加载 {len(backbone_state)} 个骨干参数（含站点校准 Bias/Gain）")
    return stage2_model


def split_param_groups(stage2_model: nn.Module):
    backbone_params = list(stage2_model.stream_local.parameters())
    if hasattr(stage2_model, 'station_bias'): backbone_params.extend(
        [stage2_model.station_bias, stage2_model.station_log_gain])
    backbone_ids = {id(p) for p in backbone_params}
    new_params = [p for p in stage2_model.parameters() if id(p) not in backbone_ids]
    return backbone_params, new_params


def apply_input_distortion(x, p_family_drop=0.10, gauss_std=0.05, n_centers=None, h_future=None, channel_offset=6):
    import torch as _t
    if not x.requires_grad and not x.is_floating_point(): return x
    out = x.clone()
    B, Cin, N = out.shape
    noise = _t.randn_like(out) * gauss_std * (out.abs().mean() + 1e-3)
    keep_mask = (_t.rand((B, 1, 1), device=out.device) > 0.5).float()
    out = out + noise * keep_mask

    if n_centers is not None and h_future is not None and p_family_drop > 0:
        nwp_block = n_centers * h_future
        for c in range(n_centers):
            if _t.rand(1).item() < p_family_drop:
                # 🆕 偏移对齐：tp_mean, tp_std, t2m 三个块
                tp_start = channel_offset + c * h_future
                tp_std_start = channel_offset + nwp_block + c * h_future
                t2m_start = channel_offset + 2 * nwp_block + c * h_future
                out[:, tp_start:tp_start + h_future, :] = 0.0
                out[:, tp_std_start:tp_std_start + h_future, :] = 0.0
                out[:, t2m_start:t2m_start + h_future, :] = 0.0
    return out