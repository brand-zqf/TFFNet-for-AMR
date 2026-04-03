import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        return x + self.pe[:, :L, :]


# TODO: Develop a lighter implementation for the frequency-domain enhancement.
class FSSM(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        self.A = nn.Parameter(torch.randn(d_model, d_state, d_state) * 0.02)
        self.D = nn.Parameter(torch.ones(d_model))

        self.B_proj = nn.Linear(d_model, d_model * d_state)
        self.C_proj = nn.Linear(d_model, d_model * d_state)

        self.freq_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 2)
        )

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _build_frequency_response(self, L: int, device, dtype):
        Freq = L // 2 + 1
        freq_idx = torch.linspace(0, 1, steps=Freq, device=device, dtype=dtype).unsqueeze(-1)
        h = self.freq_mlp(freq_idx)
        h_real, h_imag = torch.chunk(h, 2, dim=-1)
        H = torch.complex(h_real, h_imag)
        return H

    def _frequency_enhance(self, u: torch.Tensor) -> torch.Tensor:
        B, L, D = u.shape
        assert D == self.d_model

        U = torch.fft.rfft(u, dim=1)
        H = self._build_frequency_response(L, u.device, u.dtype)

        U_tilde = U * H.unsqueeze(0)
        u_tilde = torch.fft.irfft(U_tilde, n=L, dim=1)

        return u_tilde

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        assert D == self.d_model, f"Expected input dim {self.d_model}, got {D}"
        x_tilde = self._frequency_enhance(x)
        state = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []

        A = self.A

        for k in range(L):
            u_k = x[:, k, :]
            u_tilde_k = x_tilde[:, k, :]

            B_k = self.B_proj(u_k).view(B, D, self.d_state)
            C_k = self.C_proj(u_k).view(B, D, self.d_state)

            state_A = torch.einsum("bdn,dnm->bdm", state, A)
            state_B = B_k * u_tilde_k.unsqueeze(-1)
            state = state_A + state_B

            y_k = torch.sum(C_k * state, dim=-1) + self.D.unsqueeze(0) * u_tilde_k
            outputs.append(y_k)

        y = torch.stack(outputs, dim=1)
        y = self.out_proj(y)
        y = self.dropout(y)

        return y


class TimeMamba(nn.Module):
    def __init__(self, d_model: int, expand_ratio: int = 2, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        hidden_dim = d_model * expand_ratio

        self.norm = nn.LayerNorm(d_model)

        self.in_proj = nn.Linear(d_model, hidden_dim)
        self.gate_proj = nn.Linear(d_model, hidden_dim)

        self.conv = nn.Conv1d(
            hidden_dim, hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_dim
        )

        self.fssm = FSSM(
            d_model=hidden_dim,
            d_state=64,
            dropout=dropout
        )

        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x)

        a = self.in_proj(x_norm)
        a = self.conv(a.transpose(1, 2)).transpose(1, 2)
        a = F.silu(a)
        a = self.fssm(a)

        g = self.gate_proj(x_norm)
        g = F.silu(g)

        y = a * g
        y = self.out_proj(y)
        y = self.dropout(y)

        return residual + y


class FreqCNNBlock(nn.Module):
    def __init__(self, d_model: int, expand_ratio: int = 2, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        hidden_dim = d_model * expand_ratio

        self.norm = nn.LayerNorm(d_model)

        self.in_proj = nn.Linear(d_model, hidden_dim)
        self.gate_proj = nn.Linear(d_model, hidden_dim)

        self.conv = nn.Conv1d(
            hidden_dim, hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_dim
        )

        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x)

        a = self.in_proj(x_norm)
        a = self.conv(a.transpose(1, 2)).transpose(1, 2)
        a = F.gelu(a)

        g = self.gate_proj(x_norm)
        g = F.silu(g)

        y = a * g
        y = self.out_proj(y)
        y = self.dropout(y)

        return residual + y


class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.time_to_freq = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.freq_to_time = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        self.norm_t = nn.LayerNorm(d_model)
        self.norm_f = nn.LayerNorm(d_model)

        self.fuse = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, time_feat: torch.Tensor, freq_feat: torch.Tensor) -> torch.Tensor:
        t_cross, _ = self.time_to_freq(
            query=time_feat, key=freq_feat, value=freq_feat
        )
        t_cross = self.norm_t(time_feat + self.dropout(t_cross))

        f_cross, _ = self.freq_to_time(
            query=freq_feat, key=time_feat, value=time_feat
        )
        f_cross = self.norm_f(freq_feat + self.dropout(f_cross))

        t_vec = t_cross.mean(dim=1)
        f_vec = f_cross.mean(dim=1)

        fused = torch.cat([t_vec, f_vec], dim=-1)
        fused = self.fuse(fused)
        return fused


class TFFNet(nn.Module):
    def __init__(
            self,
            num_classes: int,
            iq_in_dim: int = 2,
            swt_height: int = 6,
            d_model: int = 128,
            num_heads: int = 4,
            num_time_blocks: int = 2,
            num_freq_blocks: int = 2,
            dropout: float = 0.1,
            max_len: int = 1024,
    ):
        super().__init__()

        self.iq_proj = nn.Linear(iq_in_dim, d_model)
        self.iq_pos = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.time_blocks = nn.ModuleList([
            TimeMamba(d_model=d_model, expand_ratio=2, kernel_size=3, dropout=dropout)
            for _ in range(num_time_blocks)
        ])

        self.swt_proj = nn.Linear(swt_height, d_model)
        self.swt_pos = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.freq_blocks = nn.ModuleList([
            FreqCNNBlock(d_model=d_model, expand_ratio=2, kernel_size=3, dropout=dropout)
            for _ in range(num_freq_blocks)
        ])

        self.cross_fusion = CrossAttentionFusion(
            d_model=d_model, num_heads=num_heads, dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, iq: torch.Tensor, swt: torch.Tensor) -> torch.Tensor:
        iq = iq.transpose(1, 2)
        iq = self.iq_proj(iq)
        iq = self.iq_pos(iq)

        for blk in self.time_blocks:
            iq = blk(iq)

        if swt.dim() == 4 and swt.size(1) == 1:
            swt = swt.squeeze(1)
        swt = swt.transpose(1, 2)

        swt = self.swt_proj(swt)
        swt = self.swt_pos(swt)

        for blk in self.freq_blocks:
            swt = blk(swt)

        fused = self.cross_fusion(iq, swt)
        logits = self.classifier(fused)

        return logits
