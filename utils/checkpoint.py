import os
import logging
import torch

logger = logging.getLogger(__name__)

def save_checkpoint(state, checkpoint_dir, filename="checkpoint.pth"):
    """
    Saves the PyTorch model checkpoint.
    
    Args:
        state (dict): State dictionary containing model weights, optimizer state, epoch, and metric scores.
        checkpoint_dir (str): Directory where to save the checkpoint file.
        filename (str): The filename for the checkpoint.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)
    logger.info(f"Checkpoint saved successfully to {filepath}")

def load_checkpoint(filepath, model, optimizer=None, device="cpu"):
    """
    Loads model state and optimizer state from a checkpoint file.
    
    Args:
        filepath (str): Path to the checkpoint .pth file.
        model (nn.Module): Instantiated PyTorch model.
        optimizer (Optimizer, optional): PyTorch optimizer to load state into.
        device (str): Device to map loaded states onto.
        
    Returns:
        dict: The full checkpoint state dictionary to retrieve epoch, best loss, etc.
    """
    if not os.path.exists(filepath):
        logger.error(f"Checkpoint file not found at {filepath}")
        raise FileNotFoundError(f"Checkpoint file not found at {filepath}")
        
    logger.info(f"Loading checkpoint from {filepath} onto device '{device}'...")
    checkpoint = torch.load(filepath, map_location=device)
    
    # Load model weights
    model.load_state_dict(checkpoint["state_dict"])
    
    # Load optimizer state if provided
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        logger.info("Optimizer state loaded successfully.")
        
    logger.info(f"Loaded checkpoint at epoch {checkpoint['epoch']} with best loss {checkpoint.get('best_loss', 'N/A')}")
    return checkpoint

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0, checkpoint_dir="checkpoints"):
        """
        Tracks validation loss and triggers early termination if performance stalls.
        
        Args:
            patience (int): Number of epochs to wait without improvement before stopping.
            min_delta (float): Minimum change to qualify as an improvement.
            checkpoint_dir (str): Location to save the best model weights.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_dir = checkpoint_dir
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False
        
    def __call__(self, val_loss, model, optimizer, epoch):
        """
        Evaluates current validation loss. Saves best model weights if loss improves.
        
        Args:
            val_loss (float): Validation loss from the current epoch.
            model (nn.Module): PyTorch model to save.
            optimizer (Optimizer): PyTorch optimizer state to save.
            epoch (int): Current epoch number.
            
        Returns:
            bool: True if early stopping limit is reached, False otherwise.
        """
        state = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_loss": min(self.best_loss, val_loss)
        }
        
        # Save last checkpoint (always saved to resume training if needed)
        save_checkpoint(state, self.checkpoint_dir, filename="last.pth")
        
        # Check for improvement
        if val_loss < self.best_loss - self.min_delta:
            logger.info(f"Validation loss improved from {self.best_loss:.4f} to {val_loss:.4f}. Saving best weights.")
            self.best_loss = val_loss
            self.counter = 0
            
            # Save best checkpoint
            save_checkpoint(state, self.checkpoint_dir, filename="best.pth")
        else:
            self.counter += 1
            logger.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                logger.info("Early stopping threshold triggered. Stopping training.")
                self.early_stop = True
                
        return self.early_stop
