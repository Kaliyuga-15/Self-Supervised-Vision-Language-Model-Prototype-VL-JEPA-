import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image

class DummyVLDataset(Dataset):
    def __init__(self, size=100, image_size=(3, 224, 224), text_seq_len=16, vocab_size=30522):
        self.size = size
        self.image_size = image_size
        self.text_seq_len = text_seq_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        image = torch.randn(self.image_size)
        
        input_ids = torch.randint(low=1, high=self.vocab_size, size=(self.text_seq_len,))
        input_ids[0] = 101
        input_ids[-1] = 102
        
        attention_mask = torch.ones(self.text_seq_len, dtype=torch.long)
        
        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask
        }

def get_dataloader(batch_size=8, size=100):
    dataset = DummyVLDataset(size=size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

if __name__ == "__main__":
    dl = get_dataloader()
    batch = next(iter(dl))
    print("Batch keys:", batch.keys())
    print("Image shape:", batch['image'].shape)
    print("Input IDs shape:", batch['input_ids'].shape)
