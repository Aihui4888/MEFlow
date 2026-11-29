import torch
import torch.nn as nn

class SpectralProjector(nn.Module):
    def __init__(self, in_channels=15, out_channels=15, learnable=False, seed=42):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.reset_parameters(seed)
        if not learnable:
            for p in self.parameters():
                p.requires_grad = False

    def reset_parameters(self, seed=42):
        g = torch.Generator()
        g.manual_seed(seed)
        w = torch.randn(self.conv.out_channels, self.conv.in_channels, generator=g)
        q, _ = torch.linalg.qr(w.T, mode="reduced")
        self.conv.weight.data.copy_(q.T.reshape(self.conv.out_channels, self.conv.in_channels, 1, 1))

    def forward(self, x):
        return self.conv(x)