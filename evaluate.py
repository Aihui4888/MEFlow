"""Evaluate a final MEFlow checkpoint on any supported dataset."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
from loss import reflow_predict
from model import (
    TimeConditionedUNetDepth2SimpleInjectV1_MambaCondInput,
)
from projector import SpectralProjector
from config import load_config
from metrics import compute_metrics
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


def read_training_summary(path):
    if not path.exists():
        return None
    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as summary_file:
        rows = list(csv.DictReader(summary_file))
    if len(rows) != 1:
        raise ValueError(
            f"Expected one training-summary row, got {len(rows)}"
        )
    return rows[0]


@torch.inference_mode()
def evaluate(cfg, run):
    set_seed(int(cfg.experiment.seed))
    device = get_device(cfg)
    name = str(cfg.experiment.name)
    run_dir = Path(cfg.paths.output_dir) / f"run{run}"
    checkpoint_path = run_dir / f"{name}_run{run}_best.pth"
    summary_path = run_dir / f"{name}_run{run}_training_summary.csv"
    result_path = run_dir / f"{name}_run{run}_test_result.csv"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {checkpoint_path}"
        )

    print(f"{name} | test evaluation | run{run}")
    print(f"Loading processed data: {cfg.paths.processed_data_path}")
    data = torch.load(
        cfg.paths.processed_data_path,
        map_location="cpu",
        weights_only=False,
    )
    test_loader = DataLoader(
        TensorDataset(data["test_data"], data["test_labels"]),
        batch_size=int(cfg.evaluation.batch_size),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    model = build_model(cfg, device)
    projector = build_projector(cfg, device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    if "projector" in checkpoint:
        projector.load_state_dict(
            checkpoint["projector"],
            strict=True,
        )
    model.eval()
    projector.eval()

    warmup_data, _ = next(iter(test_loader))
    warmup_data = warmup_data.to(device, non_blocking=True)
    _ = reflow_predict(
        model,
        projector,
        warmup_data,
        cfg,
    )
    synchronize(device)
    del warmup_data

    y_true = []
    y_pred = []
    inference_seconds = 0.0
    sample_count = 0

    synchronize(device)
    wall_start = time.perf_counter()

    for batch_data, batch_labels in tqdm(
        test_loader,
        desc=f"{name} run{run}",
        leave=True,
    ):
        batch_data = batch_data.to(device, non_blocking=True)

        synchronize(device)
        inference_start = time.perf_counter()
        predictions, _ = reflow_predict(
            model,
            projector,
            batch_data,
            cfg,
        )
        synchronize(device)
        inference_seconds += time.perf_counter() - inference_start

        y_true.append(batch_labels.numpy())
        y_pred.append(predictions.cpu().numpy())
        sample_count += batch_labels.numel()

    synchronize(device)
    wall_seconds = time.perf_counter() - wall_start

    y_true_array = np.concatenate(y_true)
    y_pred_array = np.concatenate(y_pred)
    metrics = compute_metrics(
        y_true_array,
        y_pred_array,
        int(cfg.dataset.num_classes),
    )
    training_summary = read_training_summary(summary_path)

    milliseconds_per_sample = (
        inference_seconds * 1000.0 / max(sample_count, 1)
    )
    samples_per_second = (
        sample_count / max(inference_seconds, 1e-12)
    )

    result = {
        "Experiment": name,
        "Dataset": str(cfg.dataset.name),
        "Group": int(cfg.experiment.group),
        "Variant": int(cfg.experiment.variant),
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
        "Model_Parameters": int(
            checkpoint["model_parameters"]
        ),
        "Trainable_Parameters": int(
            checkpoint["trainable_parameters"]
        ),
        "Best_Epoch": int(checkpoint["epoch"]),
        "Best_Val_OA_Percent": (
            float(checkpoint["best_val_oa"]) * 100.0
        ),
        "OA_Percent": float(metrics["OA"]) * 100.0,
        "AA_Percent": float(metrics["AA"]) * 100.0,
        "Kappa": float(metrics["Kappa"]),
        "Total_Training_Seconds": (
            float(training_summary["Total_Training_Seconds"])
            if training_summary is not None else float("nan")
        ),
        "Total_Training_Hours": (
            float(training_summary["Total_Training_Hours"])
            if training_summary is not None else float("nan")
        ),
        "Mean_Train_Seconds_Per_Epoch": (
            float(training_summary["Mean_Train_Seconds_Per_Epoch"])
            if training_summary is not None else float("nan")
        ),
        "Inference_Seconds": inference_seconds,
        "Evaluation_Wall_Seconds": wall_seconds,
        "Milliseconds_Per_Sample": milliseconds_per_sample,
        "Samples_Per_Second": samples_per_second,
        "Number_Of_Samples": int(sample_count),
    }
    for class_id, accuracy in enumerate(
        metrics["CA"],
        start=1,
    ):
        result[f"CA_{class_id:02d}_Percent"] = (
            float(accuracy) * 100.0
        )

    with result_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as result_file:
        writer = csv.DictWriter(
            result_file,
            fieldnames=list(result.keys()),
        )
        writer.writeheader()
        writer.writerow(result)

    print("\n================ Test result ================")
    print(f"OA: {metrics['OA'] * 100:.4f}%")
    print(f"AA: {metrics['AA'] * 100:.4f}%")
    print(f"Kappa: {metrics['Kappa']:.6f}")
    print(
        f"Training: {result['Total_Training_Hours']:.4f} h"
    )
    print(f"Inference: {inference_seconds:.4f} s")
    print(f"Per sample: {milliseconds_per_sample:.6f} ms")
    print("Per-class accuracy:")
    for class_id, accuracy in enumerate(
        metrics["CA"],
        start=1,
    ):
        print(
            f"Class {class_id:02d}: {accuracy * 100:.4f}%"
        )
    print(f"Saved result: {result_path}")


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
    evaluate(configuration, args.run)
