import os
import random
import yaml
import logging
import torch
import torch.nn as nn
from utils.vocab import Vocab
from data.dataloader import get_dataloader
from models.encoder import CNNEncoder
from models.positional import PositionalEncoding2D
from models.decoder import AttnDecoder
from models.seq2seq import NeuralLaTeXSeq2Seq
from training.engine import train_one_epoch, evaluate
from utils.checkpoint import EarlyStopping

def setup_logger(log_dir="runs"):
    """
    Sets up a logger that logs messages to both console and a file.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "train.log")
    
    # Define logging configuration
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Avoid duplicate handlers if setup multiple times
    if logger.hasHandlers():
        logger.handlers.clear()
        
    # File handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatting
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger

def main():
    # 1. Setup Logging system
    logger = setup_logger()
    logger.info("Initializing NeuralLaTeX training orchestration...")
    
    # 2. Load Config Settings
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        logger.error(f"Config file not found at {config_path}")
        raise FileNotFoundError(f"Config file not found at {config_path}")
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    # 3. Set Random Seeds for Reproducibility
    seed = config["training"].get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    # 4. Setup Device
    device = torch.device(config["training"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    logger.info(f"Executing training on hardware device: {device}")
    
    # 5. Ingest Vocabulary mapping
    vocab_path = config["data"]["vocab_path"]
    vocab = Vocab()
    vocab.load(vocab_path)
    logger.info(f"Loaded LaTeX vocabulary containing {len(vocab)} unique tokens.")
    
    # 6. Initialize DataLoaders
    logger.info("Loading train and validation datasets...")
    train_loader = get_dataloader("train", config, vocab, shuffle=True)
    val_loader = get_dataloader("val", config, vocab, shuffle=False)
    logger.info(f"Data ingestion complete. Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # 7. Instantiate Neural Network Architecture
    encoder_channels = config["model"]["encoder_channels"]
    pos_enc_dim = config["model"]["pos_enc_dim"]
    emb_dim = config["model"]["emb_dim"]
    hidden_dim = config["model"]["hidden_dim"]
    attention_dim = config["model"]["attention_dim"]
    dropout = config["model"].get("dropout", 0.2)
    
    encoder = CNNEncoder(in_channels=1, channels=encoder_channels, dropout=dropout).to(device)
    pos_encoding = PositionalEncoding2D(channels=pos_enc_dim).to(device)
    decoder = AttnDecoder(
        vocab_size=len(vocab),
        emb_dim=emb_dim,
        encoder_dim=pos_enc_dim,
        hidden_dim=hidden_dim,
        attention_dim=attention_dim,
        dropout=dropout
    ).to(device)
    
    model = NeuralLaTeXSeq2Seq(encoder, pos_encoding, decoder).to(device)
    logger.info("NeuralLaTeX sequence-to-sequence model compiled successfully.")
    
    # 8. Optimizer & Criterion Loss Setup
    learning_rate = config["training"].get("learning_rate", 0.001)
    weight_decay = config["training"].get("weight_decay", 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.PAD_IDX)
    
    # 9. Setup Checkpoint Monitor & EarlyStopping rules
    patience = config["training"].get("early_stopping_patience", 5)
    checkpoint_dir = config["training"].get("checkpoint_dir", "checkpoints")
    early_stopping = EarlyStopping(patience=patience, checkpoint_dir=checkpoint_dir)
    
    # 10. Main Epoch Training Loop
    epochs = config["training"].get("epochs", 15)
    logger.info(f"Starting training loop for {epochs} epochs...")
    
    for epoch in range(1, epochs + 1):
        logger.info(f"--- Epoch {epoch}/{epochs} ---")
        
        # Decay teacher forcing ratio from 1.0 down to 0.5 over epochs
        tf_ratio = max(0.5, 1.0 - (epoch - 1) * 0.05)
        logger.info(f"Using teacher forcing ratio: {tf_ratio:.2f}")
        
        # Train one epoch
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            clip_grad=2.0,
            teacher_forcing_ratio=tf_ratio
        )
        
        # Evaluate validation loss and accuracy metrics
        val_loss, metrics = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            vocab=vocab
        )
        
        # Structured log output
        logger.info(
            f"Epoch {epoch} Metrics: "
            f"Train Loss = {train_loss:.4f} | "
            f"Val Loss = {val_loss:.4f} | "
            f"Val Exact Match = {metrics['exact_match']:.4f} | "
            f"Val WER = {metrics['wer']:.4f}"
        )
        
        # Check early stopping / save best model state
        early_stop = early_stopping(val_loss, model, optimizer, epoch)
        if early_stop:
            logger.info("Early stopping triggered. Terminating training loop.")
            break
            
    logger.info("NeuralLaTeX training process completed successfully.")

if __name__ == "__main__":
    main()
