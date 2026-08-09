import os
import torch
from torch.utils.data import DataLoader
from data.dataset import MathDataset

def collate_fn(batch, pad_idx=0):
    """
    Custom collate function to handle batches of images and labels with varying shapes/lengths.
    
    Args:
        batch (list): List of tuples (image_tensor, label_tensor)
        pad_idx (int): Integer index for the padding token (default: 0)
        
    Returns:
        padded_images (Tensor): shape (B, 1, H_max, W_max)
        padded_labels (Tensor): shape (B, L_max)
    """
    batch_size = len(batch)
    
    # 1. Image Padding
    # Find the maximum height and width in the batch
    max_h = max(item[0].size(1) for item in batch)
    max_w = max(item[0].size(2) for item in batch)
    
    # Create target tensor filled with 1.0 (representing white normalized background)
    # Recall that transforms.Normalize((0.5,), (0.5,)) maps white (1.0) to (1.0 - 0.5)/0.5 = 1.0.
    padded_images = torch.ones(batch_size, 1, max_h, max_w, dtype=torch.float32)
    
    # 2. Label Padding
    # Find the maximum sequence length in the batch
    max_len = max(item[1].size(0) for item in batch)
    padded_labels = torch.full((batch_size, max_len), pad_idx, dtype=torch.long)
    
    # Copy data into the padded tensors
    for i, (img, lbl) in enumerate(batch):
        h, w = img.size(1), img.size(2)
        # Copy image to top-left of the padded canvas
        padded_images[i, :, :h, :w] = img
        
        # Copy label sequence
        padded_labels[i, :lbl.size(0)] = lbl
        
    return padded_images, padded_labels

def get_dataloader(split, config, vocab, shuffle=True):
    """
    Utility function to construct and return a DataLoader instance.
    
    Args:
        split (str): One of 'train' or 'val'.
        config (dict): Parsed config yaml dictionary.
        vocab (Vocab): Constructed Vocab object.
        shuffle (bool): Whether to shuffle the data.
    """
    raw_dir = config["data"]["raw_dir"]
    batch_size = config["data"]["batch_size"]
    num_workers = config["data"]["num_workers"]
    
    if split == "train":
        img_dir = os.path.join(raw_dir, "train_images")
        labels_file = os.path.join(raw_dir, "train_labels.txt")
    elif split == "val":
        img_dir = os.path.join(raw_dir, "val_images")
        labels_file = os.path.join(raw_dir, "val_labels.txt")
    else:
        raise ValueError(f"Unknown split: {split}")
        
    dataset = MathDataset(img_dir, labels_file, vocab)
    
    # Use lambda to pass vocab.PAD_IDX into collate_fn
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda b: collate_fn(b, pad_idx=vocab.PAD_IDX),
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return dataloader
