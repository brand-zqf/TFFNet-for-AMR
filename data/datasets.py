import torch
from torch.utils.data import Dataset
import numpy as np
import pickle
import h5py
from typing import Optional, Callable, Tuple


class BaseIQDataset(Dataset):
    def __init__(self, transform: Optional[Callable] = None):
        self.samples: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.snrs: Optional[np.ndarray] = None
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.samples[idx]
        y = self.labels[idx]

        x = self.transform(x) if self.transform else torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.long)
        return x, y


class RML2016Dataset(BaseIQDataset):
    def __init__(self, data_path: str, transform: Optional[Callable] = None):
        super().__init__(transform)

        with open(data_path, 'rb') as f:
            data_dict = pickle.load(f, encoding='latin1')

        samples_list = []
        labels_list = []
        snrs_list = []

        self.modulations = sorted(set([mod for (mod, snr) in data_dict.keys()]))
        self.snr_values = sorted(set([snr for (mod, snr) in data_dict.keys()]))

        self.label_map = {mod: i for i, mod in enumerate(self.modulations)}

        for (mod, snr), samples in data_dict.items():
            label = self.label_map[mod]
            num_samples = samples.shape[0]
            samples_list.append(samples)
            labels_list += [label] * num_samples
            snrs_list += [snr] * num_samples

        self.samples = np.vstack(samples_list)
        self.labels = np.array(labels_list)
        self.snrs = np.array(snrs_list)


class RML2016DatasetH5(BaseIQDataset):
    def __init__(self, data_path: str,
                 snr_select=None,
                 transform=None):
        super().__init__(transform)

        with h5py.File(data_path, 'r') as hdf:
            samples = hdf['X'][:]
            labels = hdf['Y'][:]
            snrs = hdf['Z'][:]

        labels = np.argmax(labels, axis=1)
        snrs = np.asarray(snrs).reshape(-1)

        # ===== SNR筛选 =====
        if snr_select is not None:
            mask = snrs == snr_select

            samples = samples[mask]
            labels = labels[mask]
            snrs = snrs[mask]

        self.samples = samples
        self.labels = labels
        self.snrs = snrs


class RML2018Dataset(BaseIQDataset):
    def __init__(self, data_path: str, transform: Optional[Callable] = None):
        super().__init__(transform)
        with h5py.File(data_path, 'r') as hdf:
            self.samples = hdf['X'][:]
            self.labels = hdf['Y'][:]
            self.snrs = hdf['Z'][:]
        self.labels = np.argmax(self.labels, axis=1)
        self.samples = (self.samples.transpose(0, 2, 1))


class DualBranchDataset(Dataset):
    def __init__(self, samples, labels, swt_images,
                 transform_iq=None, transform_swt=None):
        """
        samples: [N, 2, L]
        labels:  [N]
        swt_images: [N, 1, H, W]
        """
        self.samples = samples.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.swt_images = swt_images.astype(np.float32)

        self.transform_iq = transform_iq
        self.transform_swt = transform_swt

        assert len(self.samples) == len(self.labels) == len(self.swt_images), \
            "samples, labels, swt_images length mismatch"

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        iq = self.samples[idx]
        swt = self.swt_images[idx]
        label = self.labels[idx]

        if self.transform_iq is not None:
            iq = self.transform_iq(iq)
        else:
            iq = torch.tensor(iq, dtype=torch.float32)

        if self.transform_swt is not None:
            swt = self.transform_swt(swt)
        else:
            swt = torch.tensor(swt, dtype=torch.float32)

        label = torch.tensor(label, dtype=torch.long)

        return iq, swt, label
