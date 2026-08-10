import torch
import torch.nn as nn
from tqdm import tqdm

def train_one_epoch(model, dataloader, optimizer, criterion, device, clip_grad=2.0, teacher_forcing_ratio=1.0):
    """
    Trains the model for one epoch over the dataset.
    
    Args:
        model (nn.Module): The Seq2Seq model.
        dataloader (DataLoader): Training data loader.
        optimizer (Optimizer): PyTorch optimizer (e.g. Adam).
        criterion (Loss): CrossEntropyLoss module with ignore_index configured.
        device (torch.device): Device to run training on.
        clip_grad (float): Maximum norm for gradient clipping.
        teacher_forcing_ratio (float): Probability of teacher forcing.
        
    Returns:
        float: Average training loss over the epoch.
    """
    model.train()
    running_loss = 0.0
    
    # Progress bar for training batches
    pbar = tqdm(dataloader, desc="Training")
    
    for images, targets in pbar:
        images = images.to(device)
        targets = targets.to(device)
        
        # Reset gradients
        optimizer.zero_grad()
        
        # Forward pass: shape (B, target_len, vocab_size)
        outputs = model(images, targets, teacher_forcing_ratio=teacher_forcing_ratio)
        
        # Target labels are shifted: we want to predict target[1:] given target[0]
        # outputs shape: (B, target_len, vocab_size)
        # targets shape: (B, target_len)
        # We ignore index 0 of outputs and targets because outputs[:, 0] is unpredicted (placed for <SOS>)
        output_logits = outputs[:, 1:].reshape(-1, outputs.size(-1))
        target_indices = targets[:, 1:].reshape(-1)
        
        # Calculate cross entropy loss
        loss = criterion(output_logits, target_indices)
        
        # Backpropagation
        loss.backward()
        
        # Clip gradients to prevent gradient explosion
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            
        # Optimization step
        optimizer.step()
        
        # Accumulate loss
        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())
        
    epoch_loss = running_loss / len(dataloader)
    return epoch_loss

def evaluate(model, dataloader, criterion, device):
    """
    Evaluates the model over the validation dataset to compute validation loss.
    
    Args:
        model (nn.Module): The Seq2Seq model.
        dataloader (DataLoader): Validation data loader.
        criterion (Loss): CrossEntropyLoss module with ignore_index configured.
        device (torch.device): Device to run evaluation on.
        
    Returns:
        float: Average validation loss.
    """
    model.eval()
    running_loss = 0.0
    
    # Progress bar for validation batches
    pbar = tqdm(dataloader, desc="Evaluating")
    
    with torch.no_grad():
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.to(device)
            
            # During loss evaluation, we use teacher forcing (ratio = 1.0)
            # to calculate token-level CrossEntropy loss against the target sequence.
            outputs = model(images, targets, teacher_forcing_ratio=1.0)
            
            # Reshape tensors for cross entropy loss
            output_logits = outputs[:, 1:].reshape(-1, outputs.size(-1))
            target_indices = targets[:, 1:].reshape(-1)
            
            loss = criterion(output_logits, target_indices)
            
            running_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
            
    val_loss = running_loss / len(dataloader)
    return val_loss
