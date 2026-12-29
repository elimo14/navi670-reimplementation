import sys; sys.path.insert(0, ".")
import torch
from configs.train_config import get_phone_dirs, TRAIN_DRIVES
from src.graph.dataset import GNSSGraphDataset
lst = GNSSGraphDataset(get_phone_dirs(TRAIN_DRIVES), threshold=0.5)._data_list
torch.save(lst, "cache_train.pt")
print("saved", len(lst))