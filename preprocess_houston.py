import argparse
import numpy as np
import scipy.io as scio
import torch
import random
from pathlib import Path
from sklearn.decomposition import PCA

SEED = 42
PATCH_SIZE = 23
NUM_CLASSES = 15
PCA_COMPONENTS = 15
TRAIN_SAMPLES = (198, 190, 192, 188, 186, 182, 196, 191, 193, 191, 181, 192, 184, 181, 187)
VAL_SAMPLES   = (100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100)

def load_houston_data(path):
    data = scio.loadmat(path)
    hsi = data["HSI_data"].astype(np.float32)
    lidar = data["LiDAR_data"].astype(np.float32)
    labels = data["ground"].astype(np.int64)
    return hsi, lidar, labels

def apply_pca(x, num_components=15):
    h, w, c = x.shape
    x_flat = x.reshape(-1, c)
    pca = PCA(n_components=num_components, whiten=True, random_state=SEED)
    x_pca = pca.fit_transform(x_flat).reshape(h, w, num_components).astype(np.float32)
    pca_params = {
        "mean": pca.mean_.astype(np.float32),
        "components": pca.components_.astype(np.float32),
        "explained_variance": pca.explained_variance_.astype(np.float32),
        "whiten": True,
    }
    return x_pca, pca_params

def normalize(data):
    flat = data.reshape(-1, data.shape[-1] if data.ndim == 3 else 1)
    min_val = flat.min(axis=0, keepdims=True)
    max_val = flat.max(axis=0, keepdims=True)
    norm = (flat - min_val) / (max_val - min_val + 1e-8) * 2 - 1
    return norm.reshape(data.shape).astype(np.float32), min_val.squeeze(), max_val.squeeze()

def create_center_patches(hsi, lidar, labels, window_size=23):
    h, w, c_hsi = hsi.shape
    margin = (window_size - 1) // 2
    padded_hsi = np.pad(hsi, ((margin, margin), (margin, margin), (0, 0)), mode='reflect')
    padded_lidar = np.pad(lidar, ((margin, margin), (margin, margin)), mode='reflect')
    patches_list, labels_list, coords_list = [], [], []
    for i in range(h):
        for j in range(w):
            if labels[i, j] == 0:
                continue
            patch_hsi = padded_hsi[i:i+window_size, j:j+window_size, :]
            patch_lidar = padded_lidar[i:i+window_size, j:j+window_size]
            fused = np.concatenate([patch_hsi, patch_lidar[..., np.newaxis]], axis=-1)
            patches_list.append(fused)
            labels_list.append(labels[i, j])
            coords_list.append((i, j))
    patches = np.array(patches_list, dtype=np.float32)
    labels_arr = np.array(labels_list, dtype=np.int64)
    coords_arr = np.array(coords_list, dtype=np.int64)
    return patches, labels_arr, coords_arr

def stratified_sample(patches_labels, train_samples, val_samples):
    train_idx, val_idx, test_idx = [], [], []
    for cls in range(1, NUM_CLASSES+1):
        cls_indices = np.where(patches_labels == cls)[0]
        n_train = train_samples[cls-1]
        n_val = val_samples[cls-1]
        total = n_train + n_val
        if len(cls_indices) < total:
            raise ValueError(f"Class {cls} does not contain enough samples")
        chosen = np.random.choice(cls_indices, size=total, replace=False)
        train_idx.append(chosen[:n_train])
        val_idx.append(chosen[n_train:])
        test_idx.append(np.setdiff1d(cls_indices, chosen))
    train_idx = np.concatenate(train_idx)
    val_idx = np.concatenate(val_idx)
    test_idx = np.concatenate(test_idx)
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)
    return train_idx, val_idx, test_idx

def run_preprocess(raw_data_path, save_path):
    random.seed(SEED)
    np.random.seed(SEED)
    print("Loading Houston data...")
    hsi, lidar, labels = load_houston_data(raw_data_path)
    print(f"HSI shape: {hsi.shape}, LiDAR shape: {lidar.shape}")
    print(f"Applying PCA with {PCA_COMPONENTS} components...")
    hsi_pca, pca_params = apply_pca(hsi, PCA_COMPONENTS)
    print("Normalizing HSI and LiDAR...")
    hsi_norm, hsi_min, hsi_max = normalize(hsi_pca)
    lidar_norm, lidar_min, lidar_max = normalize(lidar)
    print("Creating center-labeled patches...")
    patches, patches_labels, coords = create_center_patches(hsi_norm, lidar_norm, labels, PATCH_SIZE)
    print(f"Number of valid-pixel patches: {len(patches)}")
    print("Splitting training, validation, and test sets...")
    train_idx, val_idx, test_idx = stratified_sample(patches_labels, TRAIN_SAMPLES, VAL_SAMPLES)
    train_data = patches[train_idx]
    val_data = patches[val_idx]
    test_data = patches[test_idx]
    train_labels = patches_labels[train_idx]
    val_labels = patches_labels[val_idx]
    test_labels = patches_labels[test_idx]
    train_coords = coords[train_idx]
    val_coords = coords[val_idx]
    test_coords = coords[test_idx]
    print(f"Train: {len(train_data)}, validation: {len(val_data)}, test: {len(test_data)}")
    train_data_t = torch.FloatTensor(train_data).permute(0, 3, 1, 2)
    val_data_t   = torch.FloatTensor(val_data).permute(0, 3, 1, 2)
    test_data_t  = torch.FloatTensor(test_data).permute(0, 3, 1, 2)
    train_labels_t = torch.LongTensor(train_labels - 1)
    val_labels_t   = torch.LongTensor(val_labels - 1)
    test_labels_t  = torch.LongTensor(test_labels - 1)
    train_coords_t = torch.LongTensor(train_coords)
    val_coords_t   = torch.LongTensor(val_coords)
    test_coords_t  = torch.LongTensor(test_coords)
    save_dict = {
        "train_data": train_data_t,
        "train_labels": train_labels_t,
        "train_coords": train_coords_t,
        "val_data": val_data_t,
        "val_labels": val_labels_t,
        "val_coords": val_coords_t,
        "test_data": test_data_t,
        "test_labels": test_labels_t,
        "test_coords": test_coords_t,
        "pca_params": pca_params,
        "norm_params": {
            "optical_min": torch.as_tensor(hsi_min, dtype=torch.float32),
            "optical_max": torch.as_tensor(hsi_max, dtype=torch.float32),
            "aux_min": torch.as_tensor(lidar_min, dtype=torch.float32),
            "aux_max": torch.as_tensor(lidar_max, dtype=torch.float32),
        },
        "metadata": {
            "dataset": "houston",
            "patch_size": PATCH_SIZE,
            "num_classes": NUM_CLASSES,
            "original_shape": labels.shape,
            "pca_components": PCA_COMPONENTS,
            "train_samples_per_class": TRAIN_SAMPLES,
            "val_samples_per_class": VAL_SAMPLES,
            "optical_channels": 15,
            "aux_channels": 1,
            "fused_channels": 16,
        }
    }
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(save_dict, save_path)
    print(f"Preprocessing complete. Saved to: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess Houston.")
    parser.add_argument("--raw", required=True, help="Path to Houston_data.mat")
    parser.add_argument("--output", required=True, help="Output .pt path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_preprocess(args.raw, args.output)
