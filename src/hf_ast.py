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

    def forward(self, wav, return_all=False, grl_scale=1.0):
        feats = self.extract_fbank(wav)
        if self.use_lifter:
            feats = self.apply_lifter(feats)

        # If AST is frozen and lifter is off, run AST under no_grad for 3x faster training!
        if self.frozen and not self.use_lifter:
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

        z = self.head(h_fg.to(next(self.head.parameters()).dtype)).float()
        g = self.genus(h_fg.to(self.genus.weight.dtype)).float() if self.genus is not None else None
        if return_all:
            z_dom_bg = self.dom_bg(h_bg.float()).float() if (self.dom_bg is not None and h_bg is not None) else None
            z_dom_fg = self.dom_fg(grad_reverse(h_fg.float(), grl_scale)).float() if self.dom_fg is not None else None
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
            }
        return z, g, h_fg
