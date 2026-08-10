import torch
import torch.nn as nn
from tqdm import tqdm
from utils.metrics import calculate_batch_metrics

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

def evaluate(model, dataloader, criterion, device, vocab):
    """
    Evaluates the model over the validation dataset to compute validation loss
    and accuracy metrics (Exact Match and Word Error Rate).
    
    Args:
        model (nn.Module): The Seq2Seq model.
        dataloader (DataLoader): Validation data loader.
        criterion (Loss): CrossEntropyLoss module with ignore_index configured.
        device (torch.device): Device to run evaluation on.
        vocab (Vocab): Vocabulary instance to decode tokens.
        
    Returns:
        tuple: (average_validation_loss, metrics_dictionary)
    """
    model.eval()
    running_loss = 0.0
    
    pred_strs = []
    ref_strs = []
    
    # Progress bar for validation batches
    pbar = tqdm(dataloader, desc="Evaluating")
    
    with torch.no_grad():
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.to(device)
            
            # 1. Compute validation loss (using teacher forcing)
            outputs = model(images, targets, teacher_forcing_ratio=1.0)
            output_logits = outputs[:, 1:].reshape(-1, outputs.size(-1))
            target_indices = targets[:, 1:].reshape(-1)
            loss = criterion(output_logits, target_indices)
            running_loss += loss.item()
            
            # 2. Compute evaluation predictions (autoregressive)
            predictions, _ = model.predict(
                images,
                max_len=targets.size(1),
                sos_idx=vocab.SOS_IDX,
                eos_idx=vocab.EOS_IDX
            )
            
            # Convert token indices to strings for metric computation
            for pred, ref in zip(predictions, targets):
                pred_strs.append(vocab.decode(pred))
                ref_strs.append(vocab.decode(ref))
                
            pbar.set_postfix(loss=loss.item())
            
    val_loss = running_loss / len(dataloader)
    
    # Calculate WER and Exact Match Accuracy
    metrics = calculate_batch_metrics(pred_strs, ref_strs)
    
    return val_loss, metrics
