"""Generate a full-scene classification map for any supported dataset."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from loss import reflow_predict
from model import TimeConditionedUNetDepth2SimpleInjectV1_MambaCondInput
from projector import SpectralProjector
from config import load_config


PALETTES = {
    "houston": {
        0: (0, 0, 0), 1: (0, 200, 0), 2: (255, 255, 0),
        3: (100, 255, 100), 4: (0, 128, 0), 5: (160, 82, 45),
        6: (0, 0, 255), 7: (255, 0, 0), 8: (255, 165, 0),
        9: (255, 255, 255), 10: (100, 100, 100), 11: (70, 70, 70),
        12: (150, 150, 150), 13: (200, 200, 200),
        14: (0, 255, 255), 15: (255, 20, 147),
    },
    "grss": {
        0: (0, 0, 0), 1: (255, 255, 0), 2: (255, 0, 0),
        3: (0, 0, 255), 4: (0, 255, 255), 5: (0, 255, 0),
    },
    "trento": {
        0: (0, 0, 0), 1: (255, 193, 7), 2: (220, 20, 60),
        3: (181, 101, 29), 4: (0, 80, 0), 5: (76, 187, 23),
        6: (105, 105, 105),
    },
}


def as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def load_raw(path, dataset):
    mat = sio.loadmat(path)
    if dataset in {"houston", "trento"}:
        optical = mat["HSI_data"].astype(np.float32)
        auxiliary = np.squeeze(mat["LiDAR_data"]).astype(np.float32)
        ground_truth = np.squeeze(mat["ground"]).astype(np.int64)
    elif dataset == "grss":
        optical = mat["Landsat1994"].astype(np.float32)
        auxiliary = np.squeeze(mat["ERS94_oct_03"]).astype(np.float32)
        ground_truth = np.squeeze(mat["GT"]).astype(np.int64)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return optical, auxiliary, ground_truth


def apply_training_preprocess(optical, auxiliary, processed):
    pca = processed["pca_params"]
    mean = as_numpy(pca["mean"]).astype(np.float32)
    components = as_numpy(pca["components"]).astype(np.float32)
    variance = as_numpy(pca["explained_variance"]).astype(np.float32)
    height, width, channels = optical.shape
    optical = (optical.reshape(-1, channels) - mean) @ components.T
    optical = optical / np.sqrt(variance + 1e-8)
    optical = optical.reshape(height, width, components.shape[0]).astype(np.float32)

    norm = processed["norm_params"]
    optical_min = as_numpy(norm["optical_min"]).astype(np.float32)
    optical_max = as_numpy(norm["optical_max"]).astype(np.float32)
    aux_min = as_numpy(norm["aux_min"]).astype(np.float32)
    aux_max = as_numpy(norm["aux_max"]).astype(np.float32)
    optical = (optical - optical_min) / (optical_max - optical_min + 1e-8)
    auxiliary = (auxiliary - aux_min) / (aux_max - aux_min + 1e-8)
    return (
        (optical * 2.0 - 1.0).astype(np.float32),
        (auxiliary * 2.0 - 1.0).astype(np.float32),
    )


class FullSceneDataset(Dataset):
    def __init__(self, optical, auxiliary, patch_size, coordinates=None):
        self.height, self.width = optical.shape[:2]
        self.patch_size = int(patch_size)
        self.coordinates = coordinates
        if self.coordinates is not None:
            self.coordinates = np.asarray(self.coordinates, dtype=np.int64)
            if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 2:
                raise ValueError("coordinates must have shape (N, 2)")
        pad = self.patch_size // 2
        self.optical = np.pad(
            optical, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"
        )
        self.auxiliary = np.pad(
            auxiliary, ((pad, pad), (pad, pad)), mode="reflect"
        )

    def __len__(self):
        if self.coordinates is not None:
            return len(self.coordinates)
        return self.height * self.width

    def __getitem__(self, index):
        if self.coordinates is None:
            row, col = divmod(index, self.width)
        else:
            row, col = self.coordinates[index]
        size = self.patch_size
        optical = self.optical[row : row + size, col : col + size]
        auxiliary = self.auxiliary[row : row + size, col : col + size]
        fused = np.concatenate([optical, auxiliary[..., None]], axis=-1)
        return torch.from_numpy(np.ascontiguousarray(fused.transpose(2, 0, 1)))


def label_to_rgb(labels, palette):
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for class_id, color in palette.items():
        rgb[labels == class_id] = color
    return rgb


@torch.inference_mode()
def predict(args):
    cfg, _ = load_config(args.config)
    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    processed = torch.load(args.data, map_location="cpu", weights_only=False)
    metadata = dict(processed["metadata"])
    dataset_name = str(metadata["dataset"]).lower()
    raw_optical, raw_auxiliary, ground_truth = load_raw(
        args.raw, dataset_name
    )
    optical, auxiliary = apply_training_preprocess(
        raw_optical, raw_auxiliary, processed
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = TimeConditionedUNetDepth2SimpleInjectV1_MambaCondInput(
        in_channels=int(cfg.model.in_channels),
        num_classes=int(cfg.model.num_classes),
        aux_channels=int(cfg.model.aux_channels),
        optical_channels=int(cfg.model.optical_channels),
        time_emb_dim=int(cfg.model.time_emb_dim),
        base_channels=int(cfg.model.base_channels),
    )
    projector = SpectralProjector(
        in_channels=int(cfg.projector.in_channels),
        out_channels=int(cfg.projector.out_channels),
        learnable=bool(cfg.projector.learnable),
        seed=int(cfg.experiment.seed),
    )
    model = model.to(device)
    projector = projector.to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    projector.load_state_dict(checkpoint["projector"], strict=True)
    model.eval()
    projector.eval()

    if ground_truth.shape != optical.shape[:2]:
        raise ValueError(
            "Ground-truth and optical spatial shapes do not match: "
            f"{ground_truth.shape} versus {optical.shape[:2]}"
        )

    coordinates = None
    mode = "full-scene"
    if args.mask_background:
        coordinates = np.argwhere(ground_truth != 0)
        mode = "labeled-pixel"

    dataset = FullSceneDataset(
        optical,
        auxiliary,
        metadata["patch_size"],
        coordinates=coordinates,
    )
    print(
        f"Inference mode: {mode} | pixels: {len(dataset)} / "
        f"{dataset.height * dataset.width}"
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    flat_prediction = np.empty(len(dataset), dtype=np.int16)
    offset = 0
    for fused in tqdm(loader, desc=f"{dataset_name} {mode} inference"):
        fused = fused.to(device, non_blocking=True)
        predicted, _ = reflow_predict(
            model, projector, fused, cfg
        )
        predicted = predicted.cpu().numpy().astype(np.int16) + 1
        flat_prediction[offset : offset + len(predicted)] = predicted
        offset += len(predicted)

    if coordinates is None:
        prediction = flat_prediction.reshape(dataset.height, dataset.width)
    else:
        prediction = np.zeros(
            (dataset.height, dataset.width),
            dtype=np.int16,
        )
        prediction[coordinates[:, 0], coordinates[:, 1]] = flat_prediction
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(output, label_to_rgb(prediction, PALETTES[dataset_name]))
    label_output = output.with_name(output.stem + "_labels.npy")
    np.save(label_output, prediction)
    print(f"Prediction map saved to: {output}")
    print(f"Label matrix saved to: {label_output}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Dataset YAML config")
    parser.add_argument("--data", required=True, help="Processed .pt file")
    parser.add_argument("--raw", required=True, help="Original MAT file")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="Output PNG path")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--mask-background", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    predict(parse_args())
