"""EPI-SST mean rollout and direct predictive-scale implementation.

Paper mapping:
* encoder memory and evidence generation: Methods, ``Structured Horizon
  Coupling``, paragraph ``Horizon-conditioned evidence`` (Fig.
  ``fig:model_overview`` A--B);
* renewal/delay mean recursion: paragraph ``Renewal transition`` and Eq.
  ``eq:renewal_mean`` (Fig. C);
* bounded neural corrections: paragraph ``Bounded neural controls``; and
* direct variance path: Methods, ``Uncertainty-Scale Control`` (Fig. D--E).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .PatchTST_base import PatchTSTEncoder
from .prob_heads import USSTUncertaintyHead


def _resolve_latent_width(
    d_model: int | None,
    d_z: int | None,
    d_w: int | None,
    d_z_ratio: float | None,
) -> int:
    if d_w is not None:
        return int(d_w)
    if d_z is not None:
        return int(d_z)
    if d_z_ratio is not None:
        return int(d_model * d_z_ratio)
    return int(d_model // 2) if d_model is not None else 64


def _resolve_rollout_num_heads(d_w: int) -> int:
    num_heads_w = max(1, d_w // 16)
    if d_w % num_heads_w != 0:
        num_heads_w = 1
    return num_heads_w


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        # Odd embedding widths have one fewer odd column than even columns.
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        if positions is not None:
            pe = self.pe[positions.long()]
            return x + pe.unsqueeze(0)
        return x + self.pe[: x.size(1), :].unsqueeze(0)


class _PatchTSTSSMBackbone(nn.Module):
    """Shared PatchTST encoder plus either latent rollout or direct horizon projection."""

    def __init__(
        self,
        horizon: int,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        patch_len: int = 16,
        stride: int = 8,
        dropout: float = 0.1,
        ff_mult: int = 4,
        d_z: int | None = None,
        d_w: int | None = None,
        d_z_ratio: float | None = None,
        use_latent_rollout: bool = True,
        use_attention_conditioning: bool = True,
        history_aggregation_mode: str = "self_attention",
        memory_condition_mode: str = "cross_attention",
        use_phase_adaptive_fusion: bool = False,
        phase_window: int = 4,
        use_renewal_transition: bool = False,
        renew_K: int = 6,
        renew_Kd: int = 6,
        renew_R_min: float = 0.1,
        renew_R_max: float = 4.0,
        renew_logR_step_cap: float = 0.7,
        renew_eps_cap: float = 0.3,
        renew_resid_cap: float = 0.3,
        gen_kernel: tuple | None = None,
        delay_kernel: tuple | None = None,
        renew_learn_kernels: bool = False,
        renew_independent_R: bool = False,
    ):
        super().__init__()

        self.horizon = int(horizon)
        self.d_model = int(d_model) if d_model is not None else 128
        self.d_w = _resolve_latent_width(self.d_model, d_z=d_z, d_w=d_w, d_z_ratio=d_z_ratio)
        self.stride = int(stride)
        self.use_latent_rollout = bool(use_latent_rollout)
        self.use_attention_conditioning = bool(use_attention_conditioning)
        self.history_aggregation_mode = str(history_aggregation_mode).lower().strip()
        self.memory_condition_mode = str(memory_condition_mode).lower().strip()
        self.use_phase_adaptive_fusion = bool(use_phase_adaptive_fusion)
        self.phase_window = max(3, int(phase_window))
        self.use_renewal_transition = bool(use_renewal_transition)
        self.renew_K = int(renew_K)
        self.renew_Kd = int(renew_Kd)
        self.renew_R_min = float(renew_R_min)
        self.renew_R_max = float(renew_R_max)
        self.renew_logR_step_cap = float(renew_logR_step_cap)
        self.renew_eps_cap = float(renew_eps_cap)
        self.renew_resid_cap = float(renew_resid_cap)
        self.gen_kernel_init = gen_kernel
        self.delay_kernel_init = delay_kernel
        self.renew_learn_kernels = bool(renew_learn_kernels)
        self.renew_independent_R = bool(renew_independent_R)
        if self.history_aggregation_mode not in {"self_attention", "mean_pool"}:
            raise ValueError(
                "history_aggregation_mode must be one of ['self_attention', 'mean_pool']"
            )
        if self.memory_condition_mode not in {"cross_attention", "pooled_summary"}:
            raise ValueError(
                "memory_condition_mode must be one of ['cross_attention', 'pooled_summary']"
            )

        self.encoder = PatchTSTEncoder(
            d_model=self.d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            patch_len=patch_len,
            stride=stride,
            dropout=dropout,
            ff_mult=ff_mult,
        )
        self.time_embed_h = PositionalEncoding(self.d_model, max_len=2000)
        self.layer_norm_h = nn.LayerNorm(self.d_model)

        self.time_embed_w = PositionalEncoding(self.d_w, max_len=self.horizon)
        self.layer_norm_w = nn.LayerNorm(self.d_w)

        if self.use_latent_rollout:
            self.w0 = nn.Parameter(torch.randn(1, 1, self.d_w) * 0.02)
            num_heads_w = _resolve_rollout_num_heads(self.d_w)

            self.attn_w = nn.MultiheadAttention(
                embed_dim=self.d_w,
                num_heads=num_heads_w,
                dropout=dropout,
                batch_first=True,
            )
            self.layer_norm_wb = nn.LayerNorm(self.d_w * 2)
            self.wbar_proj = nn.Linear(self.d_w * 2, self.d_w)

            self.attn_h = nn.MultiheadAttention(
                embed_dim=self.d_w,
                num_heads=num_heads_w,
                dropout=dropout,
                batch_first=True,
            )
            self.h_to_w = nn.Linear(self.d_model, self.d_w)
            self.layer_norm_wh = nn.LayerNorm(self.d_w * 2)

            if self.use_phase_adaptive_fusion:
                self.phase_encoder = nn.Sequential(
                    nn.Linear(4, self.d_w),
                    nn.GELU(),
                    nn.LayerNorm(self.d_w),
                )
                self.phase_gate = nn.Sequential(
                    nn.Linear(self.d_w * 2, self.d_w),
                    nn.GELU(),
                    nn.Linear(self.d_w, self.d_w),
                )
                # Start from the current equal-path fusion and learn phase modulation.
                nn.init.zeros_(self.phase_gate[-1].weight)
                nn.init.zeros_(self.phase_gate[-1].bias)

            self.prior_mlp = nn.Sequential(
                nn.Linear(self.d_w * 2, self.d_w),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_w, self.d_w),
            )

            self.phi_z = nn.Sequential(
                nn.Linear(self.d_w * 3, self.d_w * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_w * 2, self.d_w),
            )
        else:
            self.summary_to_w = nn.Sequential(
                nn.Linear(self.d_model, self.d_w),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_w, self.d_w),
            )

        # Renewal modules are created only when enabled AND after all baseline
        # modules, so the disabled path consumes RNG identically to the original
        # model (bit-for-bit reproducible baseline).
        if self.use_renewal_transition and self.use_latent_rollout:
            self._init_renewal_modules()

    def _default_epi_kernel(self, length: int) -> torch.Tensor:
        # Discretized, decaying, disease-agnostic prior (gamma-ish, peaks early).
        # Replace per-dataset via gen_kernel / delay_kernel config.
        k = torch.arange(1, int(length) + 1, dtype=torch.float)
        w = k * torch.exp(-k / 2.0)
        return w / w.sum()

    def _init_renewal_modules(self) -> None:
        d_w = self.d_w
        # Fixed normalized lag kernels (buffers, not learned in the main model).
        if self.gen_kernel_init is not None:
            g = torch.as_tensor(self.gen_kernel_init, dtype=torch.float).view(-1)
        else:
            g = self._default_epi_kernel(self.renew_K)
        if self.delay_kernel_init is not None:
            q = torch.as_tensor(self.delay_kernel_init, dtype=torch.float).view(-1)
        else:
            q = self._default_epi_kernel(self.renew_Kd)
        self.register_buffer("gen_kernel_buf", g / g.sum())
        self.register_buffer("delay_kernel_buf", q / q.sum())
        # Ablation: learnable kernels (softmax over logits) instead of fixed prior.
        if self.renew_learn_kernels:
            self.gen_kernel_logit = nn.Parameter(torch.log(g / g.sum() + 1e-8))
            self.delay_kernel_logit = nn.Parameter(torch.log(q / q.sum() + 1e-8))

        # Attention output -> initial state, reproduction number, bounded corrections.
        self.i_init = nn.Linear(self.d_model, self.renew_K)      # log-incidence window
        self.logR0_head = nn.Linear(d_w, 1)                      # initial log R_0
        self.dR_head = nn.Linear(d_w, 1)                         # coupled AR increment
        # Ablation: predict each R_h directly (independent) instead of AR-coupled path.
        if self.renew_independent_R:
            self.R_head_indep = nn.Linear(d_w, 1)
        self.eps_head = nn.Linear(d_w, 1)                        # bounded incidence correction
        self.resid_head = nn.Linear(d_w, 1)                      # bounded mean correction
        # Thin MONOTONE map m_h -> outcome scale: mu = softplus(scale)*m_h + bias.
        # Positive slope prevents calibrate from inverting the mechanistic signal.
        self.calibrate_log_scale = nn.Parameter(torch.zeros(1))
        self.calibrate_bias = nn.Parameter(torch.zeros(1))

    def _gen_kernel(self) -> torch.Tensor:
        if self.renew_learn_kernels:
            return torch.softmax(self.gen_kernel_logit, dim=0)
        return self.gen_kernel_buf

    def _delay_kernel(self) -> torch.Tensor:
        if self.renew_learn_kernels:
            return torch.softmax(self.delay_kernel_logit, dim=0)
        return self.delay_kernel_buf

    def _history_patch_positions(self, n_patches: int, device: torch.device) -> torch.Tensor:
        return torch.arange(0, n_patches * self.stride, self.stride, device=device)

    def _expand_output_channels(self, output: torch.Tensor, n_vars: int) -> torch.Tensor:
        if n_vars > 1:
            return output.expand(-1, -1, n_vars)
        return output

    def _encode_history(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Create patch-level encoder memory E (paper Fig. A)."""
        features, n_vars, _ = self.encoder(x)
        if n_vars == 1:
            h = features[:, 0, :, :]
        else:
            h = features.mean(dim=1)

        n_patches = h.shape[1]
        patch_positions = self._history_patch_positions(n_patches=n_patches, device=h.device)
        h = self.time_embed_h(h, positions=patch_positions)
        h = self.layer_norm_h(h)
        return h, n_vars

    def _build_direct_projection_states(self, h: torch.Tensor) -> torch.Tensor:
        batch_size = h.shape[0]
        summary = h.mean(dim=1)
        base = self.summary_to_w(summary).unsqueeze(1)
        horizon_pe = self.time_embed_w.pe[: self.horizon, :].unsqueeze(0)
        horizon_pe = horizon_pe.expand(batch_size, -1, -1)
        return self.layer_norm_w(base.expand(-1, self.horizon, -1) + horizon_pe)

    def _aggregate_history(self, wt: torch.Tensor, w_history: torch.Tensor) -> torch.Tensor:
        if self.history_aggregation_mode == "self_attention":
            attn_w, _ = self.attn_w(query=wt, key=w_history, value=w_history)
            return attn_w
        # Ablation: replace latent-history self-attention with a fixed mean summary.
        return w_history.mean(dim=1, keepdim=True).expand_as(wt)

    def _attend_history(
        self,
        wbar_t: torch.Tensor,
        h_proj: torch.Tensor,
        h_summary: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_attention_conditioning:
            if self.memory_condition_mode == "cross_attention":
                attn_h, _ = self.attn_h(query=wbar_t, key=h_proj, value=h_proj)
                return attn_h
            # Ablation: remove per-step retrieval and reuse a fixed pooled encoder summary.
            return h_summary.expand(-1, wbar_t.shape[1], -1)
        # Ablation: keep latent rollout dynamics but remove encoder-memory conditioning.
        return torch.zeros_like(wbar_t)

    def _encode_phase(self, x: torch.Tensor) -> torch.Tensor | None:
        if not self.use_phase_adaptive_fusion:
            return None

        target = x[:, -self.phase_window :, 0]
        diffs = target[:, 1:] - target[:, :-1]
        last_level = target[:, -1]
        mean_slope = diffs.mean(dim=1)
        acceleration = diffs[:, -1] - diffs[:, -2]
        volatility = diffs.std(dim=1, unbiased=False)
        descriptors = torch.stack(
            [last_level, mean_slope, acceleration, volatility], dim=-1
        )
        return self.phase_encoder(descriptors).unsqueeze(1)

    def _phase_modulate_paths(
        self,
        wbar_t: torch.Tensor,
        attn_h: torch.Tensor,
        phase_embedding: torch.Tensor | None,
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if phase_embedding is None:
            return wbar_t, attn_h

        pe_t = self.time_embed_w.pe[step_idx : step_idx + 1, :].unsqueeze(0)
        pe_t = pe_t.expand(phase_embedding.shape[0], -1, -1)
        phase_delta = torch.tanh(self.phase_gate(torch.cat([phase_embedding, pe_t], dim=-1)))
        return wbar_t * (1.0 + phase_delta), attn_h * (1.0 - phase_delta)

    def _rollout_step(
        self,
        wt: torch.Tensor,
        w_accum: list[torch.Tensor],
        h_proj: torch.Tensor,
        h_summary: torch.Tensor,
        phase_embedding: torch.Tensor | None,
        step_idx: int,
    ) -> torch.Tensor:
        """Emit one horizon-conditioned evidence state w_h.

        Paper mapping: Methods, ``Horizon-conditioned evidence`` and Fig.
        ``fig:model_overview``(B): self-attention over W_<h, cross-attention
        into encoder memory E, fusion, and the horizon positional encoding.
        """
        w_history = torch.cat(w_accum, dim=1)
        attn_w = self._aggregate_history(wt, w_history)
        wbar_input = torch.cat([wt, attn_w], dim=-1)
        wbar_t = self.wbar_proj(self.layer_norm_wb(wbar_input))

        attn_h = self._attend_history(wbar_t, h_proj, h_summary)
        wbar_t, attn_h = self._phase_modulate_paths(
            wbar_t=wbar_t,
            attn_h=attn_h,
            phase_embedding=phase_embedding,
            step_idx=step_idx,
        )
        what_t = self.layer_norm_wh(torch.cat([wbar_t, attn_h], dim=-1))

        prior_shared = self.prior_mlp(what_t)
        fuse_input = torch.cat([what_t, prior_shared], dim=-1)
        fuse_wz = self.phi_z(fuse_input)

        pe_t = self.time_embed_w.pe[step_idx : step_idx + 1, :].unsqueeze(0)
        return self.layer_norm_w(fuse_wz + pe_t)

    def _build_rollout_states(
        self, h: torch.Tensor, phase_embedding: torch.Tensor | None = None
    ):
        """Unroll the evidence states and the structured epidemic state.

        Paper mapping: the log-R, log-incidence, and delay computations below
        are the first three lines of Eq. ``eq:renewal_mean``.  ``dR``, ``eps``,
        and the later residual are the bounded controls defined immediately
        after that equation.
        """
        batch_size = h.shape[0]
        wt = self.w0.expand(batch_size, -1, -1)
        w_accum = [wt]
        h_proj = self.h_to_w(h)
        h_summary = h_proj.mean(dim=1, keepdim=True)

        renewal = self.use_renewal_transition
        if renewal:
            log_min = math.log(self.renew_R_min)
            log_max = math.log(self.renew_R_max)
            # Kernels are lag-indexed (index 0 == lag 1 for g, lag 0 for q); flip so
            # they align element-wise with the oldest-first incidence window below.
            log_g = torch.log(self._gen_kernel().flip(0) + 1e-12)
            log_q = torch.log(self._delay_kernel().flip(0) + 1e-12)
            enc_summary = h.mean(dim=1)                                     # (B, d_model)
            log_i0 = self.i_init(enc_summary)                              # (B, K) log-incidence
            log_i_list = [log_i0[:, k : k + 1] for k in range(self.renew_K)]
            log_R_prev = self.logR0_head(wt.squeeze(1))                    # (B, 1)
            R_out, i_out, m_out, eps_out = [], [], [], []

        for step_idx in range(self.horizon):
            wt = self._rollout_step(
                wt=wt,
                w_accum=w_accum,
                h_proj=h_proj,
                h_summary=h_summary,
                phase_embedding=phase_embedding,
                step_idx=step_idx,
            )
            w_accum.append(wt)

            if renewal:
                w_h = wt.squeeze(1)                                         # (B, d_w)
                if self.renew_independent_R:
                    # Ablation: each R_h predicted directly (no low-complexity AR coupling).
                    log_R_h = log_min + (log_max - log_min) * torch.sigmoid(self.R_head_indep(w_h))
                else:
                    dR = self.renew_logR_step_cap * torch.tanh(self.dR_head(w_h))
                    log_R_h = torch.clamp(log_R_prev + dR, log_min, log_max)
                recent = torch.cat(log_i_list[-self.renew_K :], dim=-1)     # (B, K) oldest-first
                conv = torch.logsumexp(log_g + recent, dim=-1, keepdim=True)
                eps = self.renew_eps_cap * torch.tanh(self.eps_head(w_h))
                log_i_h = log_R_h + conv + eps                             # (B, 1)
                log_i_list.append(log_i_h)
                recent_incl = torch.cat(log_i_list[-self.renew_Kd :], dim=-1)
                log_m_h = torch.logsumexp(log_q + recent_incl, dim=-1, keepdim=True)
                R_out.append(torch.exp(log_R_h))
                i_out.append(torch.exp(log_i_h))
                m_out.append(torch.exp(log_m_h))
                eps_out.append(eps.abs())
                log_R_prev = log_R_h

        all_w = torch.cat(w_accum[1:], dim=1)
        if renewal:
            epi_states = torch.stack(
                [torch.cat(i_out, dim=1), torch.cat(R_out, dim=1), torch.cat(m_out, dim=1)],
                dim=-1,
            )                                                              # (B, H, 3) = [i, R, m]
            eps_abs = torch.cat(eps_out, dim=1).unsqueeze(-1)              # (B, H, 1)
            return all_w, epi_states, eps_abs
        return all_w, None, None

    def _build_latent_states(self, h: torch.Tensor, x: torch.Tensor):
        if not self.use_latent_rollout:
            return self._build_direct_projection_states(h), None, None
        return self._build_rollout_states(h, phase_embedding=self._encode_phase(x))

    def _renewal_mean(self, epi_states: torch.Tensor, all_w: torch.Tensor):
        """Decode the delayed renewal signal into predictive mean mu_h.

        Paper mapping: final line of Eq. ``eq:renewal_mean``.  ``m_h`` stores
        the paper's positive delayed signal o_h; the calibrated positive scale,
        bias, and bounded residual implement alpha * o_h + b + eta_h.
        """
        m_h = epi_states[..., 2:3]
        scale = torch.nn.functional.softplus(self.calibrate_log_scale)
        resid = self.renew_resid_cap * torch.tanh(self.resid_head(all_w))
        mu = scale * m_h + self.calibrate_bias + resid
        return mu, resid.abs()

    def _init_emission_mean(self):
        self.emission_mean = nn.Linear(self.d_w, 1)
        nn.init.xavier_uniform_(self.emission_mean.weight)
        nn.init.zeros_(self.emission_mean.bias)


class PatchTST_SSM_Probabilistic(_PatchTSTSSMBackbone):
    """PatchTST encoder with optional latent rollout and Gaussian predictive head."""

    def __init__(
        self,
        horizon: int,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        patch_len: int = 16,
        stride: int = 8,
        dropout: float = 0.1,
        ff_mult: int = 4,
        d_z: int | None = None,
        d_w: int | None = None,
        d_z_ratio: float | None = None,
        use_latent_rollout: bool = True,
        use_attention_conditioning: bool = True,
        history_aggregation_mode: str = "self_attention",
        memory_condition_mode: str = "cross_attention",
        use_phase_adaptive_fusion: bool = False,
        phase_window: int = 4,
        use_renewal_transition: bool = False,
        renew_K: int = 6,
        renew_Kd: int = 6,
        renew_R_min: float = 0.1,
        renew_R_max: float = 4.0,
        renew_logR_step_cap: float = 0.7,
        renew_eps_cap: float = 0.3,
        renew_resid_cap: float = 0.3,
        gen_kernel: tuple | None = None,
        delay_kernel: tuple | None = None,
        renew_learn_kernels: bool = False,
        renew_independent_R: bool = False,
        uncertainty_act_out: bool = True,
        learn_global_logvar_bias: bool = True,
        init_global_logvar_bias: float = 0.0,
        logvar_hard_clamp_output: bool = True,
        logvar_min: float = -10.0,
        logvar_max: float = 2.0,
        sigma_detach_from_backbone: bool = False,
    ):
        super().__init__(
            horizon=horizon,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            patch_len=patch_len,
            stride=stride,
            dropout=dropout,
            ff_mult=ff_mult,
            d_z=d_z,
            d_w=d_w,
            d_z_ratio=d_z_ratio,
            use_latent_rollout=use_latent_rollout,
            use_attention_conditioning=use_attention_conditioning,
            history_aggregation_mode=history_aggregation_mode,
            memory_condition_mode=memory_condition_mode,
            use_phase_adaptive_fusion=use_phase_adaptive_fusion,
            phase_window=phase_window,
            use_renewal_transition=use_renewal_transition,
            renew_K=renew_K,
            renew_Kd=renew_Kd,
            renew_R_min=renew_R_min,
            renew_R_max=renew_R_max,
            renew_logR_step_cap=renew_logR_step_cap,
            renew_eps_cap=renew_eps_cap,
            renew_resid_cap=renew_resid_cap,
            gen_kernel=gen_kernel,
            delay_kernel=delay_kernel,
            renew_learn_kernels=renew_learn_kernels,
            renew_independent_R=renew_independent_R,
        )

        self.uncertainty_act_out = bool(uncertainty_act_out)
        self.logvar_hard_clamp_output = bool(logvar_hard_clamp_output)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.sigma_detach_from_backbone = bool(sigma_detach_from_backbone)

        self._init_emission_mean()
        self.emission_uncertainty = USSTUncertaintyHead(
            in_features=self.d_w,
            hidden_features=self.d_w,
            act_out=self.uncertainty_act_out,
        )
        self.global_logvar_bias = nn.Parameter(
            torch.full((1,), float(init_global_logvar_bias)),
            requires_grad=bool(learn_global_logvar_bias),
        )

    def _predict_logvar_from_sigma_feats(self, sigma_feats: torch.Tensor) -> torch.Tensor:
        """Map w_h directly to log variance ell_h (paper Fig. D)."""
        unct_raw = self.emission_uncertainty(sigma_feats)
        if self.uncertainty_act_out:
            std_pred = unct_raw + 1e-6
        else:
            std_pred = torch.nn.functional.softplus(unct_raw) + 1e-6
        return 2.0 * torch.log(std_pred)

    def _predict_logvar(self, latent_states: torch.Tensor) -> torch.Tensor:
        sigma_source = latent_states.detach() if self.sigma_detach_from_backbone else latent_states
        logvar_pred = self._predict_logvar_from_sigma_feats(sigma_source)
        logvar_pred = logvar_pred + self.global_logvar_bias.view(1, 1, 1)
        if self.logvar_hard_clamp_output:
            logvar_pred = torch.clamp(logvar_pred, min=self.logvar_min, max=self.logvar_max)
        return logvar_pred

    def forward(self, x: torch.Tensor) -> dict:
        """Return Gaussian-emission mean and log variance.

        Paper mapping: Methods overview and Fig. ``fig:model_overview``(E).
        The renewal branch determines ``traj`` while the structurally separate
        direct-scale branch determines ``unct``.
        """
        h, n_vars = self._encode_history(x)
        all_w, epi_states, eps_abs = self._build_latent_states(h, x=x)

        if self.use_renewal_transition and epi_states is not None:
            mean_core, resid_abs = self._renewal_mean(epi_states, all_w)
        else:
            mean_core = self.emission_mean(all_w)
        mean_pred = self._expand_output_channels(mean_core, n_vars=n_vars)
        logvar_pred = self._expand_output_channels(self._predict_logvar(all_w), n_vars=n_vars)

        out = {"traj": mean_pred, "unct": logvar_pred}
        if self.use_renewal_transition and epi_states is not None:
            R = epi_states[..., 1]
            out["epi"] = epi_states
            # Load-bearing diagnostics (detached): is renewal carrying the forecast?
            out["diag"] = {
                "R_mean": R.mean().detach(),
                "R_frac_above1": (R > 1.0).float().mean().detach(),
                "eps_abs_mean": eps_abs.mean().detach(),
                "resid_abs_mean": resid_abs.mean().detach(),
            }
        return out


class PatchTST_SSM_Point(_PatchTSTSSMBackbone):
    """Point-only counterpart sharing the same encoder/backbone design."""

    def __init__(
        self,
        horizon: int,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        patch_len: int = 16,
        stride: int = 8,
        dropout: float = 0.1,
        ff_mult: int = 4,
        d_z: int | None = None,
        d_w: int | None = None,
        d_z_ratio: float | None = None,
        use_latent_rollout: bool = True,
        use_attention_conditioning: bool = True,
        history_aggregation_mode: str = "self_attention",
        memory_condition_mode: str = "cross_attention",
        use_phase_adaptive_fusion: bool = False,
        phase_window: int = 4,
        use_renewal_transition: bool = False,
        renew_K: int = 6,
        renew_Kd: int = 6,
        renew_R_min: float = 0.1,
        renew_R_max: float = 4.0,
        renew_logR_step_cap: float = 0.7,
        renew_eps_cap: float = 0.3,
        renew_resid_cap: float = 0.3,
        gen_kernel: tuple | None = None,
        delay_kernel: tuple | None = None,
        renew_learn_kernels: bool = False,
        renew_independent_R: bool = False,
    ):
        super().__init__(
            horizon=horizon,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            patch_len=patch_len,
            stride=stride,
            dropout=dropout,
            ff_mult=ff_mult,
            d_z=d_z,
            d_w=d_w,
            d_z_ratio=d_z_ratio,
            use_latent_rollout=use_latent_rollout,
            use_attention_conditioning=use_attention_conditioning,
            history_aggregation_mode=history_aggregation_mode,
            memory_condition_mode=memory_condition_mode,
            use_phase_adaptive_fusion=use_phase_adaptive_fusion,
            phase_window=phase_window,
            use_renewal_transition=use_renewal_transition,
            renew_K=renew_K,
            renew_Kd=renew_Kd,
            renew_R_min=renew_R_min,
            renew_R_max=renew_R_max,
            renew_logR_step_cap=renew_logR_step_cap,
            renew_eps_cap=renew_eps_cap,
            renew_resid_cap=renew_resid_cap,
            gen_kernel=gen_kernel,
            delay_kernel=delay_kernel,
            renew_learn_kernels=renew_learn_kernels,
            renew_independent_R=renew_independent_R,
        )
        self._init_emission_mean()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, n_vars = self._encode_history(x)
        all_w, epi_states, eps_abs = self._build_latent_states(h, x=x)
        if self.use_renewal_transition and epi_states is not None:
            mean_core, _ = self._renewal_mean(epi_states, all_w)
        else:
            mean_core = self.emission_mean(all_w)
        return self._expand_output_channels(mean_core, n_vars=n_vars)
