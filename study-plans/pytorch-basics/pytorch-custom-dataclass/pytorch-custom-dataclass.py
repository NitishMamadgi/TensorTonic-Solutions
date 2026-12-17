import torch
from torch.utils.data import Dataset

class CSVDataset(Dataset):
    def __init__(self, data: list, label_col: int):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.label_col = label_col

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rw = self.data[idx]
        mask = torch.ones(rw.shape[0], dtype=torch.bool)
        mask[self.label_col] = False

        features = rw[mask]   #(D,)
        label = rw[self.label_col].unsqueeze(0)  #(1,)

        return (features, label)

