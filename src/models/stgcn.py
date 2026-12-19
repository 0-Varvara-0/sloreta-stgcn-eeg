from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CompactSTGCNBlock(nn.Module):
    """Блок пространственной графовой свёртки по A(t) + временной 1D-свёртки.

    При gated=True вместо прямой конкатенации [x, A x] использует остаточную
    схему h_loc + tanh(gate) * h_nbr со стартом gate ≈ init_gate, чтобы шумный
    граф не размывал локальный сигнал принудительно.
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        k_t: int = 3,
        dropout: float = 0.45,
        gated: bool = False,
        init_gate: float = 0.05,
    ) -> None:
        super().__init__()
        self.gated = gated
        if gated:
            self.conv_local = nn.Conv2d(c_in, c_out, kernel_size=1, bias=True)
            self.conv_nbr = nn.Conv2d(c_in, c_out, kernel_size=1, bias=False)
            self.gate_logits = nn.Parameter(torch.full((1, c_out, 1, 1), float(init_gate)))
        else:
            self.conv_spatial = nn.Conv2d(c_in * 2, c_out, kernel_size=1, bias=True)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv_temp = nn.Conv2d(
            c_out,
            c_out,
            kernel_size=(k_t, 1),
            padding=(k_t // 2, 0),
            bias=True,
        )
        self.bn2 = nn.BatchNorm2d(c_out)
        self.drop = nn.Dropout(dropout)
        self.residual = (
            nn.Identity()
            if c_in == c_out
            else nn.Conv2d(c_in, c_out, kernel_size=1, bias=True)
        )

    def gate_abs_mean(self) -> float | None:
        if not self.gated:
            return None
        with torch.no_grad():
            return float(torch.tanh(self.gate_logits).abs().mean().item())

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        if adj.dim() == 5:
            n_b = adj.shape[1]
            c = x.shape[1]
            assert c % n_b == 0, f"c={c} не кратно n_bands={n_b}"
            g = c // n_b
            x_g = x.view(x.shape[0], g, n_b, x.shape[2], x.shape[3])
            h_sp = torch.einsum("bntvw,bgntw->bgntv", adj, x_g).reshape_as(x)
        else:
            h_sp = torch.einsum("btvw,bctw->bctv", adj, x)

        if self.gated:
            h_lin = self.conv_local(x) + torch.tanh(self.gate_logits) * self.conv_nbr(h_sp)
        else:
            h_lin = self.conv_spatial(torch.cat([x, h_sp], dim=1))
        h = F.gelu(self.bn1(h_lin))
        h = self.drop(h)
        h = self.bn2(self.conv_temp(h))
        return F.gelu(h + self.residual(x))


class CompactSTGCN(nn.Module):
    """Ультракомпактный ST-GCN для N=20 испытуемых (68 ROI, динамические графы dwPLI)."""

    def __init__(
        self,
        n_bands: int,
        n_classes: int,
        n_roi: int = 68,
        c_hid: int = 16,
        k_t: int = 3,
        dropout: float = 0.45,
        use_strength: bool = False,
        readout: str = "roi_attn",
        gated: bool = False,
        init_gate: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.use_strength = use_strength
        self.readout = readout
        self.gated = gated
        c_in = n_bands * (2 if use_strength else 1)

        self.block1 = CompactSTGCNBlock(
            c_in, c_hid, k_t=k_t, dropout=dropout, gated=gated, init_gate=init_gate
        )
        self.band_logits = nn.Parameter(torch.zeros(n_bands))
        self.block2 = CompactSTGCNBlock(
            c_hid, c_hid, k_t=k_t, dropout=dropout, gated=gated, init_gate=init_gate
        )
        self.head_drop = nn.Dropout(dropout)

        if readout == "mean":
            self.fc = nn.Linear(c_hid, n_classes)
        elif readout == "roi_attn":
            self.attn_vec = nn.Parameter(torch.zeros(c_hid))
            self.roi_bias = nn.Parameter(torch.zeros(n_roi))
            self.fc = nn.Linear(c_hid * 2, n_classes)
        else:
            raise ValueError(f"Неизвестный readout: {readout}")

    def get_gate_stats(self) -> tuple[float | None, float | None]:
        return self.block1.gate_abs_mean(), self.block2.gate_abs_mean()

    def forward(
        self,
        x: torch.Tensor,
        adj_band: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.block1(x, adj_band)
        w_band = torch.softmax(self.band_logits, dim=0)
        adj_mix = torch.einsum("n,bntvw->btvw", w_band, adj_band)
        h = self.block2(h, adj_mix)

        h_v = h.mean(dim=2)
        if self.readout == "mean":
            logits = self.fc(self.head_drop(h_v.mean(dim=2)))
            if return_attn:
                return logits, torch.full((x.shape[0], x.shape[3]), 1.0 / x.shape[3], device=x.device)
            return logits

        scores = torch.einsum("c,bcv->bv", self.attn_vec, h_v) + self.roi_bias[None, :]
        alpha = torch.softmax(scores, dim=1)
        g_mean = h_v.mean(dim=2)
        g_attn = torch.einsum("bv,bcv->bc", alpha, h_v)
        logits = self.fc(self.head_drop(torch.cat([g_mean, g_attn], dim=1)))
        if return_attn:
            return logits, alpha
        return logits


class MiniBrainNetCNN(nn.Module):
    """Симметричная BrainNetCNN (E2E -> E2N -> N2G); psd_mode: 0=edges, 1=edges+psd, 2=psd_only."""

    def __init__(
        self,
        n_bands: int,
        n_classes: int,
        n_roi: int = 68,
        c_e2e: int = 4,
        use_psd: bool | int = False,
        dropout: float = 0.50,
        n_node_feats: int | None = None,
    ) -> None:
        super().__init__()
        self.psd_mode = int(use_psd)
        self.use_edges = self.psd_mode in (0, 1)
        self.use_psd = self.psd_mode in (1, 2)
        self.n_node_feats = int(n_bands) if n_node_feats is None else int(n_node_feats)
        self.drop = nn.Dropout(dropout)

        if self.use_edges:
            self.w_e2e = nn.Parameter(torch.empty(c_e2e, n_bands, n_roi))
            nn.init.kaiming_normal_(self.w_e2e, nonlinearity="relu")
            self.conv_skip = nn.Conv2d(n_bands, c_e2e, kernel_size=1, bias=True)
            self.bn_e = nn.BatchNorm2d(c_e2e)
            self.w_e2n = nn.Parameter(torch.zeros(c_e2e, n_roi))
            self.w_n2g = nn.Parameter(torch.zeros(c_e2e, n_roi))
            self.bn_g = nn.LayerNorm(c_e2e)

        if self.use_psd:
            self.psd_conv = nn.Conv1d(self.n_node_feats, c_e2e, kernel_size=1, bias=True)
            self.w_n2g_psd = nn.Parameter(torch.zeros(c_e2e, n_roi))
            self.bn_p = nn.LayerNorm(c_e2e)

        d_out = c_e2e * (int(self.use_edges) + int(self.use_psd))
        self.fc = nn.Linear(d_out, n_classes)

    def forward(self, mat: torch.Tensor, psd: torch.Tensor | None = None) -> torch.Tensor:
        parts = []
        if self.use_edges:
            r = torch.einsum("nbik,cbk->nci", mat, self.w_e2e)
            cross = r.unsqueeze(3) + r.unsqueeze(2)
            e = self.drop(F.gelu(self.bn_e(cross + self.conv_skip(mat))))
            h_n = torch.einsum("ncij,cj->nci", e, torch.softmax(self.w_e2n, dim=1))
            parts.append(F.gelu(self.bn_g(torch.einsum("nci,ci->nc", h_n, torch.softmax(self.w_n2g, dim=1)))))
        if self.use_psd:
            assert psd is not None, "psd обязателен при psd_mode in (1, 2)"
            hp = self.psd_conv(psd)
            parts.append(F.gelu(self.bn_p(torch.einsum("nci,ci->nc", hp, torch.softmax(self.w_n2g_psd, dim=1)))))
        g = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.fc(self.drop(g))


class SymEdgeNet(nn.Module):
    """Факторизованная модель подсетей U * M_b * U^T; psd_mode: 0=edges, 1=edges+psd, 2=psd_only."""

    def __init__(
        self,
        n_bands: int,
        n_classes: int,
        n_roi: int = 68,
        k_sub: int = 4,
        use_psd: bool | int = False,
        dropout: float = 0.45,
    ) -> None:
        super().__init__()
        self.psd_mode = int(use_psd)
        self.use_edges = self.psd_mode in (0, 1)
        self.use_psd = self.psd_mode in (1, 2)
        self.u = nn.Parameter(torch.empty(k_sub, n_roi))
        nn.init.orthogonal_(self.u)
        tri_i, tri_j = torch.triu_indices(k_sub, k_sub, offset=0)
        self.register_buffer("tri_i", tri_i)
        self.register_buffer("tri_j", tri_j)

        d_in = (n_bands * len(tri_i) if self.use_edges else 0) + (n_bands * k_sub if self.use_psd else 0)
        self.ln = nn.LayerNorm(d_in)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, n_classes)

    def forward(self, mat: torch.Tensor, psd: torch.Tensor | None = None) -> torch.Tensor:
        u_norm = F.normalize(self.u, p=2, dim=1)
        parts = []
        if self.use_edges:
            q = torch.einsum("ki,nbij,lj->nbkl", u_norm, mat, u_norm)
            parts.append(q[:, :, self.tri_i, self.tri_j].reshape(mat.shape[0], -1))
        if self.use_psd:
            assert psd is not None, "psd обязателен при psd_mode in (1, 2)"
            parts.append(torch.einsum("ki,nbi->nbk", u_norm, psd).reshape(mat.shape[0], -1))
        feat = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.fc(self.drop(self.ln(feat)))
