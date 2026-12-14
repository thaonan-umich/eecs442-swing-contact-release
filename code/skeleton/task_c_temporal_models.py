"""Task C: five-frame feature fusion, without preprocessing or classification.

Bi-GRU and CNN map (batch, 5, input_dim) to (batch, 5, output_dim).
The caller selects output[:, 2, :] for the candidate-frame classifier.
SingleFrameMeanPooling returns one (batch, output_dim) window feature directly.
"""

from numbers import Real
import torch
from torch import Tensor, nn


def _validate_settings(input_dim: int, output_dim: int, dropout: float) -> None:
    for name, value in (("input_dim", input_dim), ("output_dim", output_dim)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, Real)
        or (not 0 <= dropout < 1)
    ):
        raise ValueError("dropout must be a number in [0, 1)")


def _validate_input(x: Tensor, input_dim: int) -> None:
    if not isinstance(x, Tensor):
        raise TypeError("input must be a torch.Tensor")
    if x.ndim != 3 or x.shape[1] != 5 or x.shape[2] != input_dim:
        raise ValueError(f"expected (batch, 5, {input_dim}), got {tuple(x.shape)}")
    if x.shape[0] == 0:
        raise ValueError("batch must contain at least one sample")
    if not x.is_floating_point():
        raise TypeError("input must use a floating-point dtype (normally float32)")


class BiGRUTemporal(nn.Module):
    """One bidirectional GRU layer and output dropout.

    Args:
        input_dim: Features per frame (24 for 2D, 36 for 3D).
        output_dim: Features per output frame; defaults to 64.
        dropout: Output dropout probability, not GRU's inter-layer dropout.

    Each direction has ceil(output_dim / 2) hidden units. An odd output_dim
    uses a learned output projection; an even output_dim uses no projection.
    Hidden states start at zero on every forward call and are never cached.
    """

    def __init__(self, input_dim: int, output_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        _validate_settings(input_dim, output_dim, dropout)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = (output_dim + 1) // 2
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        merged_dim = 2 * self.hidden_dim
        self.projection = (
            nn.Identity()
            if merged_dim == output_dim
            else nn.Linear(merged_dim, output_dim)
        )
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: Tensor) -> Tensor:
        _validate_input(x, self.input_dim)
        sequence, _ = self.gru(x)
        return self.dropout(self.projection(sequence))


class TemporalCNN(nn.Module):
    """Two noncausal temporal convolutions with a five-frame receptive field.

    Both layers use kernel=3, stride=1, dilation=1 and symmetric zero padding=1.
    No pooling, normalization, residual connection or classification is applied.
    The center output covers all five real frames; edge outputs use padding.
    """

    def __init__(self, input_dim: int, output_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        _validate_settings(input_dim, output_dim, dropout)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.layers = nn.Sequential(
            nn.Conv1d(input_dim, output_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Conv1d(output_dim, output_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: Tensor) -> Tensor:
        _validate_input(x, self.input_dim)
        return self.layers(x.transpose(1, 2)).transpose(1, 2).contiguous()


class SingleFrameMeanPooling(nn.Module):
    """Shared single-frame encoder followed by mean feature pooling.

    Input: (batch, 5, input_dim). Output: (batch, output_dim).
    Each frame passes independently through the same Linear + GELU encoder.
    Pooling averages encoded features, not raw coordinates or class scores.
    Dropout is applied after pooling and disabled by eval(). There is no
    positional encoding, recurrence, convolution or missing-frame masking.
    """

    def __init__(self, input_dim: int, output_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        _validate_settings(input_dim, output_dim, dropout)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.frame_encoder = nn.Sequential(nn.Linear(input_dim, output_dim), nn.GELU())
        self.dropout = nn.Dropout(float(dropout))

    def encode_frames(self, x: Tensor) -> Tensor:
        """Return independent per-frame features of shape (batch, 5, H)."""
        _validate_input(x, self.input_dim)
        return self.frame_encoder(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.encode_frames(x).mean(dim=1))


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count parameters, excluding frozen parameters unless explicitly requested."""
    return sum(
        (
            p.numel()
            for p in module.parameters()
            if p.requires_grad or not trainable_only
        )
    )
