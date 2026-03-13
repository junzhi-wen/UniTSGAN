import glob
import os
import re

import numpy as np
import torch
from torch.utils.data import Dataset


class TSFileReader:
    def __init__(self, data_dir, pattern=None):
        data_paths = glob.glob(os.path.join(data_dir, "*"))
        if not data_paths:
            raise FileNotFoundError(f"No files found under {data_dir}")

        if pattern is None:
            selected_paths = data_paths
        else:
            selected_paths = [path for path in data_paths if re.search(pattern, path)]

        input_paths = [path for path in selected_paths if os.path.isfile(path) and path.endswith(".ts")]
        if not input_paths:
            raise FileNotFoundError(f"No .ts files found for pattern {pattern!r} in {data_dir}")

        self.file_path = input_paths[0]
        self.labels = []
        self.max_len = 0
        self.feature_dim = 0
        self.data = None
        self._read_file()

    def _read_file(self):
        with open(self.file_path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()

        data_started = False
        raw_data = []

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() == "@data":
                data_started = True
                continue
            if not data_started:
                continue

            parts = line.split(":") if ":" in line else line.split(",")
            instance = []

            if parts[-1].startswith("{") and parts[-1].endswith("}"):
                series_parts = parts
            else:
                series_parts = parts[:-1]
                label = parts[-1].strip()
                if label.isdigit():
                    self.labels.append(int(label))
                else:
                    try:
                        self.labels.append(float(label))
                    except ValueError:
                        self.labels.append(label)

            for series in series_parts:
                values = [
                    float(value)
                    for value in series.strip().strip("{}").split(",")
                    if value.strip() != ""
                ]
                instance.append(values)
            raw_data.append(instance)

        raw_data = np.array(raw_data, dtype=object)
        self.max_len = max(len(sequence) for instance in raw_data for sequence in instance)

        padded = []
        for instance in raw_data:
            padded_instance = []
            for sequence in instance:
                padded_instance.append(list(sequence) + [0.0] * (self.max_len - len(sequence)))
            padded.append(padded_instance)

        data = np.array(padded, dtype=np.float32)
        if data.ndim == 2:
            data = np.expand_dims(data, axis=1)

        self.feature_dim = data.shape[1]
        self.data = np.transpose(data, (0, 2, 1))


class NumpyNormalizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def normalize(self, array):
        eps = np.finfo(np.float32).eps
        if self.mean is None:
            self.mean = np.mean(array, axis=(0, 1), keepdims=True)
            self.std = np.std(array, axis=(0, 1), keepdims=True)
        return (array - self.mean) / (self.std + eps)

    def denormalize(self, array):
        if self.mean is None or self.std is None:
            raise ValueError("Normalizer must be fit before denormalize")
        eps = np.finfo(np.float32).eps
        return array * (self.std + eps) + self.mean


class LabelSplitter:
    def __init__(self, labels, minority_class):
        labels = np.array(labels)
        if isinstance(minority_class, (list, tuple, set)):
            minority = set(minority_class)
        else:
            minority = {minority_class}
        self.minority_indices = np.where(np.isin(labels, list(minority)))[0]
        self.majority_indices = np.where(~np.isin(labels, list(minority)))[0]


def binarize_labels(labels, minority_class):
    labels = np.array(labels)
    if isinstance(minority_class, (list, tuple, set)):
        minority = set(minority_class)
    else:
        minority = {minority_class}
    return np.isin(labels, list(minority)).astype(np.int64)


def balance_binary_classes_by_undersampling(data_array, labels, minority_class=1, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    minority_idx = np.where(labels == minority_class)[0]
    majority_idx = np.where(labels != minority_class)[0]
    if len(minority_idx) == 0 or len(majority_idx) == 0:
        raise ValueError("Both classes must be present for balancing")
    sampled_majority = rng.choice(majority_idx, size=len(minority_idx), replace=False)
    selected = np.concatenate([minority_idx, sampled_majority])
    rng.shuffle(selected)
    return data_array[selected], labels[selected]


def balance_binary_classes_by_oversampling(data_array, labels, minority_class=1, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    minority_idx = np.where(labels == minority_class)[0]
    majority_idx = np.where(labels != minority_class)[0]
    if len(minority_idx) == 0 or len(majority_idx) == 0:
        raise ValueError("Both classes must be present for balancing")
    sampled_minority = rng.choice(minority_idx, size=len(majority_idx), replace=True)
    selected = np.concatenate([majority_idx, sampled_minority])
    rng.shuffle(selected)
    return data_array[selected], labels[selected]


class ArrayDataset(Dataset):
    def __init__(self, data, labels=None):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = None if labels is None else torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if self.labels is None:
            return self.data[index]
        return self.data[index], self.labels[index]
