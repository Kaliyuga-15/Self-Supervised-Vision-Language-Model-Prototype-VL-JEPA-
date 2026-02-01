import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import functional as F
from tqdm import tqdm
import argparse

from data import get_dataloader
from model import VLJEPA

def info_nce_loss(preds, targets, temperature=0.07):
    preds = F.normalize(preds, dim=1)
    targets = F.normalize(targets, dim=1)
    
    logits = torch.matmul(preds, targets.transpose(0, 1))
    logits /= temperature
    
    batch_size = preds.shape[0]
    labels = torch.arange(batch_size).to(preds.device)
    
    loss = F.cross_entropy(logits, labels)
    return loss

def train(args):
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.backends.mps.is_available():
            device = torch.device("mps")
    print(f"Using device: {device}")
    
    dataloader = get_dataloader(batch_size=args.batch_size, size=args.dataset_size)
    
    print(f"Initializing model (Pretrained={args.pretrained})...")
    model = VLJEPA(pretrained=args.pretrained).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    
    model.train()
    
    for epoch in range(args.epochs):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch in pbar:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            optimizer.zero_grad()
            
            pred_emb, target_emb = model(images, input_ids, attention_mask)
            
            loss = info_nce_loss(pred_emb, target_emb)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        print(f"Epoch {epoch+1} Average Loss: {total_loss / len(dataloader):.4f}")

    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--dataset_size", type=int, default=20)
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained weights (will download)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default=None, help="Force device (cpu/cuda/mps)")
    
    args = parser.parse_args()
    train(args)
