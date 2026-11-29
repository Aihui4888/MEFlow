"""Train the final MEFlow model on any supported dataset."""

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
from loss import reflow_loss, reflow_predict
from model import (
    TimeConditionedUNetDepth2SimpleInjectV1_MambaCondInput,
)
from projector import SpectralProjector
from config import load_config
from seed import set_seed


def get_device(cfg):
    use_cuda = (
        cfg.experiment.device == "cuda"
        and torch.cuda.is_available()
    )
    return torch.device("cuda" if use_cuda else "cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_model(cfg, device):
    if int(cfg.model.depth) != 2:
        raise ValueError("The released MEFlow model uses a two-level U-Net")
    if int(cfg.model.base_channels) != 64:
        raise ValueError("The released MEFlow model uses base_channels=64")
    return TimeConditionedUNetDepth2SimpleInjectV1_MambaCondInput(
        in_channels=int(cfg.model.in_channels),
        num_classes=int(cfg.model.num_classes),
        aux_channels=int(cfg.model.aux_channels),
        optical_channels=int(cfg.model.optical_channels),
        time_emb_dim=int(cfg.model.time_emb_dim),
        base_channels=int(cfg.model.base_channels),
    ).to(device)


def build_projector(cfg, device):
    return SpectralProjector(
        in_channels=int(cfg.projector.in_channels),
        out_channels=int(cfg.projector.out_channels),
        learnable=bool(cfg.projector.learnable),
        seed=int(cfg.experiment.seed),
    ).to(device)


@torch.no_grad()
def evaluate_validation(model, projector, loader, cfg, device):
    model.eval()
    projector.eval()
    correct = 0
    total = 0

    for batch_data, batch_labels in loader:
        batch_data = batch_data.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)
        predictions, _ = reflow_predict(
            model,
            projector,
            batch_data,
            cfg,
        )
        correct += predictions.eq(batch_labels).sum().item()
        total += batch_labels.numel()

    return correct / max(total, 1)


def train(cfg, run):
    set_seed(int(cfg.experiment.seed))
    device = get_device(cfg)
    name = str(cfg.experiment.name)

    run_dir = Path(cfg.paths.output_dir) / f"run{run}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / f"{name}_run{run}_best.pth"
    epoch_times_path = run_dir / f"{name}_run{run}_epoch_times.csv"
    summary_path = run_dir / f"{name}_run{run}_training_summary.csv"

    print(
        f"{name} | run{run} | seed={cfg.experiment.seed} | "
        f"depth={cfg.model.depth} | base={cfg.model.base_channels} | "
        f"ODE steps={cfg.reflow.ode.steps}"
    )
    print(f"Loading processed data: {cfg.paths.processed_data_path}")
    data = torch.load(
        cfg.paths.processed_data_path,
        map_location="cpu",
        weights_only=False,
    )

    train_loader = DataLoader(
        TensorDataset(data["train_data"], data["train_labels"]),
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    # A separate deterministic loader is used only to measure Train OA.
    # It runs at the same interval as validation and does not affect updates.
    train_eval_loader = DataLoader(
        TensorDataset(data["train_data"], data["train_labels"]),
        batch_size=int(cfg.evaluation.batch_size),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        TensorDataset(data["val_data"], data["val_labels"]),
        batch_size=int(cfg.evaluation.batch_size),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    model = build_model(cfg, device)
    projector = build_projector(cfg, device)

    model_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )
    projector_parameters = sum(
        parameter.numel() for parameter in projector.parameters()
    )
    trainable_parameters = sum(
        parameter.numel()
        for parameter in list(model.parameters())
        + list(projector.parameters())
        if parameter.requires_grad
    )
    print(
        f"Model parameters={model_parameters:,} | "
        f"trainable parameters={trainable_parameters:,}"
    )

    parameters = list(model.parameters())
    if bool(cfg.projector.learnable):
        parameters += list(projector.parameters())

    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(cfg.training.epochs),
    )

    epochs = int(cfg.training.epochs)
    val_every = int(cfg.training.val_every)
    best_val_oa = -1.0
    best_epoch = -1
    train_seconds_total = 0.0
    train_evaluation_seconds_total = 0.0
    validation_seconds_total = 0.0
    epoch_seconds_total = 0.0

    timing_fields = [
        "Experiment",
        "Run",
        "Epoch",
        "Train_Loss",
        "Train_OA_Percent",
        "Val_OA_Percent",
        "Learning_Rate",
        "Train_Seconds",
        "Train_Evaluation_Seconds",
        "Validation_Seconds",
        "Epoch_Total_Seconds",
        "Cumulative_Seconds",
    ]

    synchronize(device)
    training_wall_start = time.perf_counter()

    with epoch_times_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as timing_file:
        writer = csv.DictWriter(
            timing_file,
            fieldnames=timing_fields,
        )
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            synchronize(device)
            epoch_start = time.perf_counter()
            model.train()
            projector.train(bool(cfg.projector.learnable))
            total_loss = 0.0

            synchronize(device)
            train_start = time.perf_counter()
            for batch_data, batch_labels in tqdm(
                train_loader,
                desc=f"{name} run{run} epoch {epoch}/{epochs}",
                leave=False,
            ):
                batch_data = batch_data.to(
                    device,
                    non_blocking=True,
                )
                batch_labels = batch_labels.to(
                    device,
                    non_blocking=True,
                )
                loss_dict = reflow_loss(
                    model,
                    projector,
                    batch_data,
                    batch_labels,
                    cfg,
                )
                loss = loss_dict["loss"]

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.training.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        parameters,
                        float(cfg.training.grad_clip),
                    )
                optimizer.step()
                total_loss += loss.item()

            synchronize(device)
            train_seconds = time.perf_counter() - train_start
            train_seconds_total += train_seconds
            scheduler.step()

            mean_loss = total_loss / max(len(train_loader), 1)
            train_oa = None
            val_oa = None
            train_evaluation_seconds = 0.0
            validation_seconds = 0.0

            if epoch % val_every == 0 or epoch == epochs:
                synchronize(device)
                train_evaluation_start = time.perf_counter()
                train_oa = evaluate_validation(
                    model,
                    projector,
                    train_eval_loader,
                    cfg,
                    device,
                )
                synchronize(device)
                train_evaluation_seconds = (
                    time.perf_counter() - train_evaluation_start
                )
                train_evaluation_seconds_total += (
                    train_evaluation_seconds
                )

                synchronize(device)
                validation_start = time.perf_counter()
                val_oa = evaluate_validation(
                    model,
                    projector,
                    val_loader,
                    cfg,
                    device,
                )
                synchronize(device)
                validation_seconds = (
                    time.perf_counter() - validation_start
                )
                validation_seconds_total += validation_seconds

                print(
                    f"{name} run{run} epoch {epoch:03d}/{epochs} | "
                    f"loss={mean_loss:.6f} | "
                    f"train_OA={train_oa * 100:.4f}% | "
                    f"val_OA={val_oa * 100:.4f}% | "
                    f"train={train_seconds:.3f}s | "
                    f"train_eval={train_evaluation_seconds:.3f}s | "
                    f"val={validation_seconds:.3f}s | "
                    f"lr={scheduler.get_last_lr()[0]:.3e}"
                )

                if val_oa > best_val_oa:
                    best_val_oa = val_oa
                    best_epoch = epoch
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "projector": projector.state_dict(),
                            "epoch": int(epoch),
                            "best_val_oa": float(best_val_oa),
                            "run": int(run),
                            "seed": int(cfg.experiment.seed),
                            "experiment": name,
                            "model_parameters": int(
                                model_parameters
                            ),
                            "projector_parameters": int(
                                projector_parameters
                            ),
                            "trainable_parameters": int(
                                trainable_parameters
                            ),
                            "mamba_placement": str(
                                cfg.mamba.placement
                            ),
                            "ode_steps": int(
                                cfg.reflow.ode.steps
                            ),
                        },
                        checkpoint_path,
                    )
                    print(
                        f"Saved best checkpoint: {checkpoint_path}"
                    )

            synchronize(device)
            epoch_seconds = time.perf_counter() - epoch_start
            cumulative_seconds = (
                time.perf_counter() - training_wall_start
            )
            epoch_seconds_total += epoch_seconds

            writer.writerow(
                {
                    "Experiment": name,
                    "Run": int(run),
                    "Epoch": int(epoch),
                    "Train_Loss": f"{mean_loss:.10f}",
                    "Train_OA_Percent": (
                        ""
                        if train_oa is None
                        else f"{train_oa * 100.0:.8f}"
                    ),
                    "Val_OA_Percent": (
                        ""
                        if val_oa is None
                        else f"{val_oa * 100.0:.8f}"
                    ),
                    "Learning_Rate": (
                        f"{scheduler.get_last_lr()[0]:.12e}"
                    ),
                    "Train_Seconds": f"{train_seconds:.6f}",
                    "Train_Evaluation_Seconds": (
                        f"{train_evaluation_seconds:.6f}"
                    ),
                    "Validation_Seconds": (
                        f"{validation_seconds:.6f}"
                    ),
                    "Epoch_Total_Seconds": (
                        f"{epoch_seconds:.6f}"
                    ),
                    "Cumulative_Seconds": (
                        f"{cumulative_seconds:.6f}"
                    ),
                }
            )
            timing_file.flush()

    synchronize(device)
    total_training_seconds = (
        time.perf_counter() - training_wall_start
    )

    summary = {
        "Experiment": name,
        "Dataset": str(cfg.dataset.name),
        "Run": int(run),
        "Seed": int(cfg.experiment.seed),
        "Depth": int(cfg.model.depth),
        "Base_Channels": int(cfg.model.base_channels),
        "Patch_Size": int(cfg.dataset.patch_size),
        "ODE_Steps": int(cfg.reflow.ode.steps),
        "Mamba_Placement": str(cfg.mamba.placement),
        "Mamba_d_state": int(cfg.mamba.d_state),
        "Mamba_d_conv": int(cfg.mamba.d_conv),
        "Mamba_Expand": int(cfg.mamba.expand),
        "Mamba_Share_Weights": bool(cfg.mamba.share_weights),
        "Epochs": epochs,
        "Best_Epoch": int(best_epoch),
        "Best_Val_OA_Percent": best_val_oa * 100.0,
        "Model_Parameters": int(model_parameters),
        "Projector_Parameters": int(projector_parameters),
        "Trainable_Parameters": int(trainable_parameters),
        "Total_Training_Seconds": total_training_seconds,
        "Total_Training_Minutes": total_training_seconds / 60.0,
        "Total_Training_Hours": total_training_seconds / 3600.0,
        "Train_Loop_Seconds": train_seconds_total,
        "Train_Evaluation_Seconds": train_evaluation_seconds_total,
        "Validation_Seconds": validation_seconds_total,
        "Mean_Train_Seconds_Per_Epoch": (
            train_seconds_total / epochs
        ),
        "Mean_Total_Seconds_Per_Epoch": (
            epoch_seconds_total / epochs
        ),
        "Checkpoint_Path": str(checkpoint_path),
    }
    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as summary_file:
        writer = csv.DictWriter(
            summary_file,
            fieldnames=list(summary.keys()),
        )
        writer.writeheader()
        writer.writerow(summary)

    print(
        f"Training complete | {name} run{run} | "
        f"best epoch={best_epoch} | "
        f"best Val OA={best_val_oa * 100:.4f}% | "
        f"total={total_training_seconds / 3600.0:.4f} h"
    )
    print(f"Training summary: {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(CURRENT_DIR / "configs" / "houston.yaml"),
    )
    parser.add_argument(
        "--run",
        type=int,
        choices=[1, 2],
        required=True,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    configuration, _ = load_config(args.config)
    train(configuration, args.run)
