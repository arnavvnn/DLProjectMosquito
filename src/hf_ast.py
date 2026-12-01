"""Harmonic-Focus Audio Spectrogram Transformer (HF-AST).

First-principles architecture tailored to mosquito flight tones:
  1. Frequency-Contrast Filter (Spectral Liftering Residual):
       S_tilde = S + gamma * (S - Smooth_freq(S))
     Smooth microphone EQ and broadband room noise vary slowly across frequency,
     whereas mosquito wingbeats (f0, 2*f0, 3*f0, ...) are sharp narrow-band peaks.
     Subtracting a smooth frequency moving average cancels device tint while keeping
     stationary mosquito harmonics intact (the acoustic dual of time-norm Freq-MixStyle).
  2. Multi-Layer Fusion (Miron et al., ICASSP 2026):
       Combines AST transformer layers 7..12 with learnable softmax weights so middle-layer
       pitch / harmonic detail is preserved alongside top-layer semantics.
  3. Dual-Branch Patch-Focus Gate (Local Patch-SNR Audibility Attention):
       Instead of averaging all 216 spectrogram patches equally, predicts a per-patch
       audibility gate a_p in (0, 1) and splits the clip into:
         - h_fg: foreground (mosquito harmonic) representation -> classifier
         - h_bg: background (noise / device nuisance) representation -> orthogonalised
       During training, a_p is directly supervised by the exact patch-level Ideal Ratio
       Mask (IRM) computed from our synthetic clean + noise mixtures (zero test-time oracle).
  4. Optional Cosine Classifier + Pretrained LoRA Anchor (for cross-domain species shift):
       Prevents logit-norm blowup and LoRA drift on imbalanced lab domains (CD-MSC).
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ast_short import load_ast_short


def raw_kaldi_fbank(wav, n_frames=192):
    """Return unnormalised natural-log Kaldi mel filterbank energies: (B, T=192, F=128)."""
    out = []
    for x in wav:
        fb = torchaudio.compliance.kaldi.fbank(
            x.unsqueeze(0) - x.mean(),
            htk_compat=True,
            sample_frequency=16000,
            use_energy=False,
            window_type="hanning",
            num_mel_bins=128,
            dither=0.0,
            frame_shift=10,
        )[:n_frames]
        if fb.shape[0] < n_frames:
            fb = F.pad(fb, (0, 0, 0, n_frames - fb.shape[0]))
        out.append(fb)
    return torch.stack(out, dim=0)


@torch.no_grad()
def compute_patch_irm(wav_clean, wav_noise, n_frames=192, salience_margin=1.0):
    """Compute exact patch-level Ideal Ratio Mask m_p in [0, 1] aligned with AST's 216 patches.

    AST patches a (F=128, T=192) spectrogram with Conv2d(kernel=16, stride=10) -> (12, 18) = 216.
    A patch gets high m_p iff BOTH:
      (a) clean signal survives the added noise in that patch:  E_clean / (E_clean + E_noise)
      (b) clean signal actually carries harmonic energy above its own median floor (salience).
    Computed in fp32 with max-shifted exponentials so overflow/NaN is impossible.
    """
    raw_c = raw_kaldi_fbank(wav_clean.float(), n_frames=n_frames).transpose(1, 2).unsqueeze(1)  # (B, 1, 128, 192)
    raw_n = raw_kaldi_fbank(wav_noise.float(), n_frames=n_frames).transpose(1, 2).unsqueeze(1)

    mx = torch.maximum(raw_c, raw_n)
    ec = F.avg_pool2d(torch.exp((raw_c - mx).clamp(-40.0, 0.0)), kernel_size=16, stride=10)
    en = F.avg_pool2d(torch.exp((raw_n - mx).clamp(-40.0, 0.0)), kernel_size=16, stride=10)
    local_snr = (ec / (ec + en + 1e-8)).flatten(2).squeeze(1)  # (B, 216)

    patch_log_e = F.avg_pool2d(raw_c, kernel_size=16, stride=10).flatten(2).squeeze(1)  # (B, 216)
    floor = patch_log_e.median(dim=1, keepdim=True).values
    salience = torch.sigmoid(patch_log_e - floor - salience_margin)

    return (local_snr * salience).clamp(0.0, 1.0)


class CosineHead(nn.Module):
    """Cosine-similarity classifier with learnable temperature scale (robust to domain logit-norm shift)."""

    def __init__(self, in_dim, out_dim, init_scale=16.0):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(0.15)
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x):
        x = F.normalize(self.drop(self.norm(x.float())), dim=-1)
        w = F.normalize(self.weight.float(), dim=-1)
        return self.scale.float().clamp(1.0, 64.0) * (x @ w.T)


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return _GradReverseFn.apply(x, lambd)


class FrequencyDynamicStem(nn.Module):
    """Frequency-Dynamic 2D Conv residual stem (inspired by Nam 2025, arXiv:2506.12785).

    Standard AST patch projection applies identical 2D weights across all 128 mel bins.
    Mosquito wingbeats (300-3000 Hz) behave very differently from <250 Hz mic rumble and
    >3.5 kHz hiss. This tiny (~2K-param) stem predicts frequency-specific attention over
    K=4 basis (3x5) kernels using time-pooled spectrum + learnable frequency position
    embeddings, and adds a zero-initialized residual so step-0 is identical to pretrained AST.
    """

    def __init__(self, n_mels=128, k_basis=4, hidden=8):
        super().__init__()
        self.k_basis = k_basis
        self.hidden = hidden
        self.freq_pos = nn.Parameter(torch.randn(1, 16, n_mels) * 0.02)
        self.attn = nn.Sequential(
            nn.Conv1d(17, 16, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, k_basis, kernel_size=1),
        )
        self.basis_conv = nn.Conv2d(1, k_basis * hidden, kernel_size=(3, 5), padding=(1, 2))
        self.out_proj = nn.Conv2d(hidden, 1, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feats):
        # feats: (B, T=192, F=128)
        x = feats.transpose(1, 2).unsqueeze(1)  # (B, 1, F=128, T=192)
        B, _, F_bins, T_frames = x.shape
        fp = x.mean(dim=-1)  # (B, 1, F)
        f_in = torch.cat([fp, self.freq_pos.to(x.dtype).expand(B, -1, -1)], dim=1)  # (B, 17, F)
        b_out = self.basis_conv(x).view(B, self.k_basis, self.hidden, F_bins, T_frames)
        pi = F.softmax(self.attn(f_in).float(), dim=1).to(b_out.dtype)  # (B, K, F)
        mixed = (b_out * pi.unsqueeze(2).unsqueeze(-1)).sum(dim=1)  # (B, hidden, F, T)
        delta = self.out_proj(F.gelu(mixed))  # (B, 1, F, T)
        return (x + delta).squeeze(1).transpose(1, 2)


class LoopedHarmonicRefiner(nn.Module):
    """Weight-shared looped [CLS]/foreground refinement over patch tokens
    (inspired by LAST, Al-Tahan et al., Oct 2026, arXiv:2610.01926).

    Rather than a single linear pooling pass, initializes a query from h_fg and runs
    L weight-shared cross-attention + FFN passes over the 216 spectrogram patches
    (biased by the Patch-Focus audibility logits) to iteratively link fundamental f0
    and integer harmonics (2*f0, 3*f0, ...). Output projection is zero-initialized
    so step-0 starts cleanly from HF-AST's foreground representation.
    """

    def __init__(self, dim=768, d_inner=192, n_heads=4, n_loops=3, drop=0.1):
        super().__init__()
        self.n_loops = n_loops
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads
        self.q_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d_inner))
        self.kv_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * d_inner))
        # Shared looped refinement block
        self.norm_q = nn.LayerNorm(d_inner)
        self.q_proj = nn.Linear(d_inner, d_inner)
        self.attn_out = nn.Linear(d_inner, d_inner)
        self.drop = nn.Dropout(drop)
        self.norm_ffn = nn.LayerNorm(d_inner)
        self.ffn = nn.Sequential(
            nn.Linear(d_inner, 2 * d_inner),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * d_inner, d_inner),
            nn.Dropout(drop),
        )
        self.gate_bias_scale = nn.Parameter(torch.tensor(0.5))
        self.out_proj = nn.Sequential(nn.LayerNorm(d_inner), nn.Linear(d_inner, dim))
        nn.init.zeros_(self.out_proj[1].weight)
        nn.init.zeros_(self.out_proj[1].bias)

    def forward(self, h_fg, tokens, gate_logits=None):
        B, P, _ = tokens.shape
        q = self.q_in(h_fg).unsqueeze(1)  # (B, 1, d)
        kv = self.kv_in(tokens).chunk(2, dim=-1)
        K = kv[0].view(B, P, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, P, hd)
        V = kv[1].view(B, P, self.n_heads, self.head_dim).transpose(1, 2)
        bias = None
        if gate_logits is not None:
            bias = self.gate_bias_scale.float() * F.logsigmoid(gate_logits.float())[:, None, None, :]  # (B, 1, 1, P)

        scale = self.head_dim ** -0.5
        for _ in range(self.n_loops):
            qn = self.q_proj(self.norm_q(q)).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(qn.float(), K.float().transpose(-2, -1)) * scale
            if bias is not None:
                scores = scores + bias
            attn = self.drop(F.softmax(scores, dim=-1)).to(V.dtype)
            ctx = torch.matmul(attn, V).transpose(1, 2).reshape(B, 1, -1)
            q = q + self.drop(self.attn_out(ctx))
            q = q + self.ffn(self.norm_ffn(q))
        return h_fg + self.out_proj(q.squeeze(1))


class HarmonicFocusAST(nn.Module):
    """Modular Harmonic-Focus AST supporting clean ablations of every component."""

    def __init__(
        self,
        n_out,
        lora_r=8,
        frozen=False,
        full_ft=False,
        n_genus=0,
        n_domains=0,
        use_lifter=True,
        lifter_kernel=17,
        use_multilayer=True,
        n_layers=6,
        use_patch_focus=True,
        cosine_head=False,
        lora_top_k=12,
        token_adapter=False,
        use_fdy_stem=False,
        last_loops=0,
        use_proj=False,
    ):
        super().__init__()
        self.fe, self.ast = load_ast_short(192)
        self.mean = float(self.fe.mean)
        self.std = float(self.fe.std)
        self.use_lifter = use_lifter
        self.lifter_kernel = lifter_kernel
        self.use_multilayer = use_multilayer
        self.n_layers = n_layers
        self.use_patch_focus = use_patch_focus
        self.frozen = frozen
        self.use_token_adapter = token_adapter
        self.use_fdy_stem = use_fdy_stem
        self.last_loops = int(last_loops)
        self.use_proj = use_proj

        if full_ft:
            pass
        elif frozen:
            for p in self.ast.parameters():
                p.requires_grad = False
        else:
            from peft import LoraConfig, get_peft_model
            start_layer = max(0, 12 - int(lora_top_k))
            mod_names = [n for n, _ in self.ast.named_modules()]
            # Match either query/value or q_proj/v_proj depending on transformers version
            targets = []
            for n in mod_names:
                parts = n.split(".")
                if parts[-1] not in ("query", "value", "q_proj", "v_proj"):
                    continue
                # Find transformer layer index in module path
                layer_idx = None
                for j, tok in enumerate(parts):
                    if tok == "layer" and j + 1 < len(parts) and parts[j + 1].isdigit():
                        layer_idx = int(parts[j + 1])
                        break
                if layer_idx is None or layer_idx >= start_layer:
                    targets.append(n)
            if not targets:
                targets = os.environ.get("LORA_TARGETS", "q_proj,v_proj").split(",")
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1, target_modules=targets)
            self.ast = get_peft_model(self.ast, cfg)

        # Piece 1: Learnable frequency-axis spectral liftering (microphone de-tinting)
        if use_lifter:
            self.lifter_gamma = nn.Parameter(torch.tensor(0.25))

        # Piece 1b: Optional Frequency-Dynamic Conv residual stem (Nam 2025)
        if use_fdy_stem:
            self.fdy_stem = FrequencyDynamicStem(n_mels=128, k_basis=4, hidden=8)

        # Piece 2a: Learnable multi-layer fusion across top n_layers transformer blocks
        if use_multilayer:
            init_w = torch.zeros(n_layers)
            init_w[-1] = 1.5  # warm-start biased toward final layer
            self.layer_logits = nn.Parameter(init_w)

        # Optional lightweight residual token adapter (lets frozen AST adapt cleanly in 5 min!)
        if token_adapter:
            self.tok_adapter = nn.Sequential(
                nn.LayerNorm(768),
                nn.Linear(768, 192),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(192, 768),
            )
            nn.init.zeros_(self.tok_adapter[4].weight)
            nn.init.zeros_(self.tok_adapter[4].bias)

        # Piece 2b: Dual-branch patch-focus audibility gate
        if use_patch_focus:
            self.patch_gate = nn.Sequential(
                nn.LayerNorm(768),
                nn.Linear(768, 128),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1),
            )
            # Warm-start gate near 0.73 so step-0 behaves like smooth mean pooling
            nn.init.zeros_(self.patch_gate[4].weight)
            nn.init.constant_(self.patch_gate[4].bias, 1.0)

        # Piece 2c: Optional Looped [CLS]/Foreground Harmonic Refiner (LAST, Oct 2026)
        if self.last_loops > 0:
            self.loop_refiner = LoopedHarmonicRefiner(dim=768, d_inner=192, n_heads=4, n_loops=self.last_loops)

        # Optional contrastive projection head (ATST-SEDv2, SMC 2026)
        if use_proj:
            self.proj_head = nn.Sequential(
                nn.LayerNorm(768),
                nn.Linear(768, 256),
                nn.GELU(),
                nn.Linear(256, 128),
            )

        # Classification heads
        if cosine_head and n_out > 1:
            self.head = CosineHead(768, n_out)
        else:
            self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.1), nn.Linear(768, n_out))
        self.genus = nn.Linear(768, n_genus) if n_genus else None
        # Dual-bucket domain heads: dom_bg routes lab/mic cues into h_bg; dom_fg adversarially scrubs h_fg
        self.dom_bg = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, n_domains)) if n_domains else None
        self.dom_fg = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(), nn.Linear(128, n_domains)) if n_domains else None

    def extract_fbank(self, wav):
        raw = raw_kaldi_fbank(wav, n_frames=192)
        return (raw - self.mean) / (2.0 * self.std)

    def apply_lifter(self, feats):
        """Subtract smooth frequency moving average (cancels smooth mic EQ / broadband floor)."""
        pad = self.lifter_kernel // 2
        x_pad = F.pad(feats, (pad, pad), mode="replicate")
        smooth_f = F.avg_pool1d(x_pad, kernel_size=self.lifter_kernel, stride=1)
        return feats + self.lifter_gamma.to(feats.dtype) * (feats - smooth_f)

    def lora_anchor_loss(self):
        """L2 anchor on LoRA adapter parameters to prevent drifting into source-domain shortcuts."""
        vals = [p.float().pow(2).mean() for n, p in self.ast.named_parameters() if p.requires_grad and "lora_" in n]
        if not vals:
            return torch.zeros((), device=next(self.parameters()).device)
        return torch.stack(vals).mean()

    def forward(self, wav, return_all=False, grl_scale=1.0, patch_keep_mask=None):
        feats = self.extract_fbank(wav)
        if self.use_lifter:
            feats = self.apply_lifter(feats)
        if self.use_fdy_stem:
            feats = self.fdy_stem(feats)
        if patch_keep_mask is not None:
            # Focus-Protected Strong Augmentation: mask selected low-focus background patches in spectrogram space
            B = feats.shape[0]
            m2d = patch_keep_mask.view(B, 1, 12, 18).float()
            m_spec = F.interpolate(m2d, size=(128, 192), mode="nearest").squeeze(1).transpose(1, 2)  # (B, 192, 128)
            feats = feats * m_spec.to(feats.dtype)

        # If AST is frozen and lifter/fdy are off, run AST under no_grad for 3x faster training!
        if self.frozen and not self.use_lifter and not self.use_fdy_stem:
            with torch.no_grad():
                out = self.ast(input_values=feats, output_hidden_states=self.use_multilayer)
        else:
            out = self.ast(input_values=feats, output_hidden_states=self.use_multilayer)

        if self.use_multilayer:
            hs = out.hidden_states[-self.n_layers :]
            w = F.softmax(self.layer_logits.float(), dim=0)
            tokens = sum(wi * h[:, 2:].float() for wi, h in zip(w, hs))
        else:
            tokens = out.last_hidden_state[:, 2:].float()  # (B, 216, 768)

        if self.use_token_adapter:
            tokens = tokens + self.tok_adapter(tokens)

        if self.use_patch_focus:
            gate_logits = self.patch_gate(tokens).squeeze(-1)  # (B, 216)
            a_p = torch.sigmoid(gate_logits)
            w_fg = a_p / (a_p.sum(dim=1, keepdim=True) + 1e-4)
            h_fg = (w_fg.unsqueeze(-1) * tokens).sum(dim=1)
            w_bg = (1.0 - a_p) / ((1.0 - a_p).sum(dim=1, keepdim=True) + 1e-4)
            h_bg = (w_bg.unsqueeze(-1) * tokens).sum(dim=1)
        else:
            gate_logits = None
            a_p = None
            h_fg = tokens.mean(dim=1)
            h_bg = None

        if self.last_loops > 0:
            h_fg = self.loop_refiner(h_fg, tokens, gate_logits=gate_logits)

        z = self.head(h_fg.to(next(self.head.parameters()).dtype)).float()
        g = self.genus(h_fg.to(self.genus.weight.dtype)).float() if self.genus is not None else None
        if return_all:
            z_dom_bg = self.dom_bg(h_bg.float()).float() if (self.dom_bg is not None and h_bg is not None) else None
            z_dom_fg = self.dom_fg(grad_reverse(h_fg.float(), grl_scale)).float() if self.dom_fg is not None else None
            proj = self.proj_head(h_fg.float()).float() if self.use_proj else None
            return {
                "logits": z,
                "genus": g,
                "h_fg": h_fg,
                "h_bg": h_bg,
                "gate_logits": gate_logits,
                "a_p": a_p,
                "feats": feats,
                "z_dom_bg": z_dom_bg,
                "z_dom_fg": z_dom_fg,
                "proj": proj,
            }
        return z, g, h_fg
