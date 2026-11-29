"""Center-supervised conditional-flow objective and Euler prediction."""

import torch
import torch.nn.functional as F


def split_optical_aux(fused_data, optical_channels):
    if fused_data.ndim != 4:
        raise ValueError(
            f"Expected NCHW data, got shape {tuple(fused_data.shape)}"
        )
    if fused_data.shape[1] <= optical_channels:
        raise ValueError(
            "Expected optical plus auxiliary channels, "
            f"got {fused_data.shape[1]}"
        )
    optical = fused_data[:, :optical_channels, :, :]
    auxiliary = fused_data[:, optical_channels:, :, :]
    return optical, auxiliary


def make_label_target(labels, num_classes, patch_size):
    batch_size = labels.shape[0]
    target = F.one_hot(
        labels.long(),
        num_classes=num_classes,
    ).float()
    target = target * 2.0 - 1.0
    return target.view(batch_size, num_classes, 1, 1).expand(
        -1,
        -1,
        patch_size,
        patch_size,
    )


def reflow_loss(model, projector, fused_data, labels, cfg):
    batch_size = fused_data.shape[0]
    device = fused_data.device
    patch_size = int(cfg.dataset.patch_size)
    center_pos = int(cfg.dataset.center_pos)
    num_classes = int(cfg.dataset.num_classes)
    optical_channels = int(cfg.dataset.optical_channels)

    optical, auxiliary = split_optical_aux(
        fused_data,
        optical_channels,
    )
    x0 = projector(optical)
    x1 = make_label_target(labels, num_classes, patch_size)

    t = torch.rand(batch_size, 1, 1, 1, device=device)
    x_t = (1.0 - t) * x0 + t * x1
    target_v = x1 - x0

    model_input = torch.cat([x_t, auxiliary], dim=1)
    pred_v = model(
        model_input,
        t.view(batch_size, 1),
        optical,
        auxiliary,
    )

    pred_center = pred_v[:, :, center_pos, center_pos]
    target_center = target_v[:, :, center_pos, center_pos]
    mse_loss = F.mse_loss(pred_center, target_center)
    return {"loss": mse_loss, "mse": mse_loss}


@torch.no_grad()
def reflow_predict(model, projector, fused_data, cfg):
    model.eval()
    projector.eval()

    batch_size = fused_data.shape[0]
    device = fused_data.device
    center_pos = int(cfg.dataset.center_pos)
    optical_channels = int(cfg.dataset.optical_channels)
    steps = int(cfg.reflow.ode.steps)
    if steps != 1:
        raise ValueError(
            "The released MEFlow model is fixed to one ODE step; "
            f"got {steps}"
        )

    optical, auxiliary = split_optical_aux(
        fused_data,
        optical_channels,
    )
    z = projector(optical)
    dt = 1.0 / steps

    for step in range(steps):
        t = torch.full(
            (batch_size, 1),
            step / steps,
            device=device,
        )
        model_input = torch.cat([z, auxiliary], dim=1)
        velocity = model(
            model_input,
            t,
            optical,
            auxiliary,
        )
        z = z + velocity * dt

    logits = z[:, :, center_pos, center_pos]
    predictions = torch.argmax(logits, dim=1)
    return predictions, logits
