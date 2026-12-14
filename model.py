import torch, torch.nn as nn

class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 5, stride, 2, bias=False); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 5, 1, 2, bias=False);     self.b2 = nn.BatchNorm1d(cout)
        self.sc = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
        self.act = nn.ReLU()
    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.act(y + (x if self.sc is None else self.sc(x)))

class ResNet1D(nn.Module):
    """Small 1D ResNet encoder -> 128-d feature."""
    def __init__(self, widths=(32, 64, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, widths[0], 7, 1, 3, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU())
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            layers += [Block(cin, w, 1 if i == 0 else 2), Block(w, w, 1)]; cin = w
        self.body = nn.Sequential(*layers)
        self.dim = cin
    def forward(self, x):                   # x: (B, L)
        h = self.body(self.stem(x.unsqueeze(1)))
        return torch.cat([h.mean(-1)], dim=-1)

class Classifier(nn.Module):
    def __init__(self, encoder, n_out):
        super().__init__()
        self.enc, self.head = encoder, nn.Linear(encoder.dim, n_out)
    def forward(self, x):
        return self.head(self.enc(x))
