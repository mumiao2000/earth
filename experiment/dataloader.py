import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class EpidemicDataset(Dataset):
    def __init__(self, data_path, adj_path, window_size, horizon, train_ratio, val_ratio):
        # Load raw data
        self.data = np.loadtxt(data_path, delimiter=',')  # (T, N)
        self.num_timesteps, self.num_regions = self.data.shape

        # Load adjacency matrix
        self.adj_matrix = self._get_adjacency_matrix(adj_path)

        self.window_size = window_size
        self.horizon = horizon

        # Split indices by time
        train_size = int(self.num_timesteps * train_ratio)
        val_size = int(self.num_timesteps * (train_ratio + val_ratio))

        self.train_idx = range(window_size - 1, train_size - horizon)
        self.val_idx = range(train_size, val_size - horizon)
        self.test_idx = range(val_size, self.num_timesteps - horizon)

    def _get_adjacency_matrix(self, adj_path: str) -> torch.Tensor:
        adj_matrix = np.loadtxt(adj_path, delimiter=',')
        return torch.tensor(adj_matrix, dtype=torch.float32)

    def _create_sequences(self, idx_set):
        n = len(idx_set)
        x = torch.zeros((n, self.window_size, self.num_regions))
        y = torch.zeros((n, self.num_regions))

        for i, idx in enumerate(idx_set):
            start = idx - self.window_size + 1
            end = idx + 1

            x[i] = torch.from_numpy(self.data[start:end])
            y[i] = torch.from_numpy(self.data[end - 1 + self.horizon])

        return x, y

    def get_dataloader(self, batch_size, mode='train', shuffle=True):
        if mode == 'train':
            idx_set = self.train_idx
        elif mode == 'val':
            idx_set = self.val_idx
        elif mode == 'test':
            idx_set = self.test_idx
        else:
            raise ValueError("mode must be 'train', 'val' or 'test'")

        x, y = self._create_sequences(idx_set)
        dataset = torch.utils.data.TensorDataset(x, y)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    dataset = EpidemicDataset(
        data_path="./data/us_hhs.txt",
        adj_path="./data/us_hhs-adj.txt",
        window_size=12,
        horizon=5,
        train_ratio=0.6,
        val_ratio=0.2
    )

    train_loader = dataset.get_dataloader(batch_size=32, mode='train', shuffle=True)
    for x_batch, y_batch in train_loader:
        print("Input batch shape:", x_batch.shape)  # (batch_size, window_size, num_regions)
        print("Target batch shape:", y_batch.shape)  # (batch_size, num_regions)
        break