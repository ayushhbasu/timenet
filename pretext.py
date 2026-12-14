"""Composite pretext task: predict WHICH temporal corruptions were applied.

Three binary corruptions -> 8 classes (the RotNet analogue of 4 rotations):
  bit0  time reversal      x[::-1]
  bit1  sign flip          -x        (up/down mirror)
  bit2  half swap          [A|B] -> [B|A]  (breaks temporal continuity)

Each corruption is only detectable if the series has the matching structure
(e.g. reversal/sign need asymmetry such as the leverage effect), which is exactly
what the encoder must learn to represent.
"""
import torch

N_CLASSES = 8
NAMES = ["reverse", "sign", "swap"]

def apply(x, labels, active=(0, 1, 2)):
    """x: (B, L) tensor, labels: (B,) ints in [0,8). Bits not in `active` are forced to 0."""
    out = x.clone()
    labels = labels.clone()
    for bit in range(3):
        if bit not in active:
            labels &= ~(1 << bit)
    m = (labels & 1).bool();        out[m] = out[m].flip(-1)
    m = ((labels >> 1) & 1).bool(); out[m] = -out[m]
    m = ((labels >> 2) & 1).bool()
    if m.any():
        h = out.shape[-1] // 2
        out[m] = torch.cat([out[m][:, h:], out[m][:, :h]], dim=-1)
    return out, labels

def sample(x, active=(0, 1, 2)):
    labels = torch.randint(0, N_CLASSES, (x.shape[0],))
    return apply(x, labels, active)
