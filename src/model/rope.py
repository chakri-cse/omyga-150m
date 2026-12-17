import torch
import torch.nn as nn

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2

    x1 = x[..., :half]
    x2 = x[..., half:]

    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10_000.0,
    ):
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even.")

        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32)
                / head_dim
            )
        )

        positions = torch.arange(
            max_seq_len,
            dtype=torch.float32,
        )

        freqs = torch.outer(positions, inv_freq)

        # LLaMA-style RoPE layout
        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer(
            "cos_cached",
            emb.cos(),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            emb.sin(),
            persistent=False,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        seq_len = q.shape[-2]

        cos = self.cos_cached[:seq_len].to(
            device=q.device,
            dtype=q.dtype,
        )[None, None, :, :]

        sin = self.sin_cached[:seq_len].to(
            device=q.device,
            dtype=q.dtype,
        )[None, None, :, :]

        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)

        return q, k