"""Load the AudioSet-pretrained Audio Spectrogram Transformer (AST) for short inputs.

Hugging Face's ASTModel re-initialises the positional embeddings at random when
max_length differs from the 1024-frame checkpoint (it reports a size MISMATCH).
That silently discards part of the pretraining. The original AST code instead
slices the pretrained (12 frequency x 101 time) positional-embedding grid along
time. This module reproduces that behaviour.
"""
import torch
from transformers import ASTFeatureExtractor, ASTModel, ASTConfig

CKPT = "MIT/ast-finetuned-audioset-10-10-0.4593"


def n_time_patches(n_frames, patch=16, stride=10):
    return (n_frames - patch) // stride + 1


def load_ast_short(n_frames=192, ckpt=CKPT):
    """Return (feature_extractor, model) for n_frames log-mel frames (10 ms hop)."""
    full = ASTModel.from_pretrained(ckpt)
    cfg = ASTConfig.from_pretrained(ckpt, max_length=n_frames)
    short = ASTModel(cfg)
    sd = full.state_dict()
    pe = sd["embeddings.position_embeddings"]          # [1, 2 + 12*101, 768]
    n_extra = 2                                        # CLS + distillation tokens
    f_dim = n_time_patches(cfg.num_mel_bins, 16, cfg.frequency_stride)   # 12
    t_full = (pe.shape[1] - n_extra) // f_dim                            # 101
    t_new = n_time_patches(n_frames, 16, cfg.time_stride)
    grid = pe[:, n_extra:].reshape(1, f_dim, t_full, -1)
    start = t_full // 2 - t_new // 2                   # centre cut, as in the AST repo
    grid = grid[:, :, start:start + t_new]
    sd["embeddings.position_embeddings"] = torch.cat(
        [pe[:, :n_extra], grid.reshape(1, f_dim * t_new, -1)], dim=1)
    missing, unexpected = short.load_state_dict(sd, strict=True), None
    fe = ASTFeatureExtractor.from_pretrained(ckpt, max_length=n_frames)
    return fe, short.eval()


if __name__ == "__main__":
    fe, m = load_ast_short(192)
    print(m.embeddings.position_embeddings.shape)
