import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_2d_crossscan import Mamba2D_CrossScan
from projector import SpectralProjector


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mpconv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))
    def forward(self, x): return self.mpconv(x)


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x//2, diff_x-diff_x//2, diff_y//2, diff_y-diff_y//2])
        return self.conv(torch.cat([x2, x1], dim=1))


# Mamba-enhanced condition encoder.
class OpticalEncoder_Mamba(nn.Module):
    def __init__(self, in_channels=15, out_dim=128):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.mamba1 = Mamba2D_CrossScan(
            dim=32, d_state=16, d_conv=4, expand=2, share_weights=True,
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.mamba2 = Mamba2D_CrossScan(
            dim=64, d_state=16, d_conv=4, expand=2, share_weights=True,
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, out_dim)
    def forward(self, optical):
        feat = self.conv1(optical)
        feat = self.mamba1(feat)
        feat = self.conv2(feat)
        feat = self.mamba2(feat)
        feat = self.conv3(feat)
        feat = feat.view(feat.size(0), -1)
        return self.fc(feat)


class SAREncoder_Mamba(nn.Module):
    def __init__(self, in_channels=1, out_dim=64):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        )
        self.mamba1 = Mamba2D_CrossScan(
            dim=16, d_state=16, d_conv=4, expand=2, share_weights=True,
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(32, out_dim)
    def forward(self, aux):
        feat = self.conv1(aux)
        feat = self.mamba1(feat)
        feat = self.conv2(feat)
        feat = feat.view(feat.size(0), -1)
        return self.fc(feat)


class TimeConditionedUNetDepth2SimpleInjectV1_MambaCondInput(nn.Module):
    def __init__(self, in_channels=16, num_classes=15, aux_channels=1,
                 optical_channels=15, time_emb_dim=128, base_channels=64):
        super().__init__()
        self.num_classes = num_classes

        # Mamba-enhanced condition encoders.
        self.optical_encoder = OpticalEncoder_Mamba(in_channels=optical_channels, out_dim=128)
        self.sar_encoder = SAREncoder_Mamba(in_channels=aux_channels, out_dim=64)

        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim), nn.SiLU(), nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.opt_adapter2 = nn.Linear(128, base_channels * 4)
        self.opt_adapter1 = nn.Linear(128, base_channels * 2)
        self.opt_adapter0 = nn.Linear(128, base_channels)
        self.sar_adapter2 = nn.Linear(64, base_channels * 4)
        self.sar_adapter1 = nn.Linear(64, base_channels * 2)
        self.sar_adapter0 = nn.Linear(64, base_channels)
        self.time_adapter2 = nn.Linear(time_emb_dim, base_channels * 4)
        self.time_adapter1 = nn.Linear(time_emb_dim, base_channels * 2)
        self.time_adapter0 = nn.Linear(time_emb_dim, base_channels)

        # Mamba module at the full-resolution input stage.
        self.mamba_input = Mamba2D_CrossScan(
            dim=base_channels, d_state=16, d_conv=4, expand=2, share_weights=True,
        )

        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.up1 = Up(base_channels * 4, base_channels * 2, base_channels * 2)
        self.up2 = Up(base_channels * 2, base_channels, base_channels)
        self.outc = nn.Conv2d(base_channels, num_classes, 1)

    def forward(self, x, t, optical_patch, aux_patch):
        t_emb = self.time_mlp(t)
        opt_feat = self.optical_encoder(optical_patch)
        sar_feat = self.sar_encoder(aux_patch)

        opt2 = self.opt_adapter2(opt_feat)[:, :, None, None]
        opt1 = self.opt_adapter1(opt_feat)[:, :, None, None]
        opt0 = self.opt_adapter0(opt_feat)[:, :, None, None]
        sar2 = self.sar_adapter2(sar_feat)[:, :, None, None]
        sar1 = self.sar_adapter1(sar_feat)[:, :, None, None]
        sar0 = self.sar_adapter0(sar_feat)[:, :, None, None]
        time2 = self.time_adapter2(t_emb)[:, :, None, None]
        time1 = self.time_adapter1(t_emb)[:, :, None, None]
        time0 = self.time_adapter0(t_emb)[:, :, None, None]

        e0 = self.inc(x)
        e0 = self.mamba_input(e0)

        e1 = self.down1(e0)
        e2 = self.down2(e1)

        e2 = e2 + opt2 + sar2 + time2
        e1 = e1 + opt1 + sar1 + time1
        e0 = e0 + opt0 + sar0 + time0

        d1 = self.up1(e2, e1)
        d2 = self.up2(d1, e0)
        return self.outc(d2)


# Short public name. The original class name is retained so checkpoints made
# with the final experimental implementation remain straightforward to use.
MEFlow = TimeConditionedUNetDepth2SimpleInjectV1_MambaCondInput


def build_model_and_projector(metadata, seed=42, learnable_projector=False):
    """Build the final model from processed-dataset metadata."""
    num_classes = int(metadata["num_classes"])
    optical_channels = int(metadata["optical_channels"])
    aux_channels = int(metadata.get("aux_channels", 1))
    model = MEFlow(
        in_channels=num_classes + aux_channels,
        num_classes=num_classes,
        aux_channels=aux_channels,
        optical_channels=optical_channels,
        time_emb_dim=128,
        base_channels=64,
    )
    projector = SpectralProjector(
        in_channels=optical_channels,
        out_channels=num_classes,
        learnable=learnable_projector,
        seed=seed,
    )
    return model, projector
