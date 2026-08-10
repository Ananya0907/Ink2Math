import os
import random
import yaml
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

def main():
    # 1. Load Hyperparameters Config
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    # 2. Set Random Seeds for Reproducibility
    seed = config["training"].get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    # 3. Setup Hardware Device
    device = torch.device(config["training"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Executing training on device: {device}")
    
    # 4. Ingest Vocabulary mapping
    vocab_path = config["data"]["vocab_path"]
    vocab = Vocab()
    vocab.load(vocab_path)
    print(f"Loaded LaTeX vocabulary: {len(vocab)} unique tokens.")
    
    # 5. Initialize DataLoaders
    print("Loading datasets...")
    train_loader = get_dataloader("train", config, vocab, shuffle=True)
    val_loader = get_dataloader("val", config, vocab, shuffle=False)
    print(f"Data ingestion complete. Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # 6. Instantiate Neural Network Architecture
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
    print(f"NeuralLaTeX sequence-to-sequence model compiled.")
    
    # 7. Optimizer & Criterion Loss Setup
    learning_rate = config["training"].get("learning_rate", 0.001)
    weight_decay = config["training"].get("weight_decay", 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.PAD_IDX)
    
    # 8. Setup Checkpoint Monitor & EarlyStopping rules
    patience = config["training"].get("early_stopping_patience", 5)
    checkpoint_dir = config["training"].get("checkpoint_dir", "checkpoints")
    early_stopping = EarlyStopping(patience=patience, checkpoint_dir=checkpoint_dir)
    
    # 9. Main Epoch Training Loop
    epochs = config["training"].get("epochs", 15)
    print(f"Starting training loop for {epochs} epochs...")
    
    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")
        
        # Train one epoch
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            clip_grad=2.0,
            teacher_forcing_ratio=1.0  # Full teacher forcing during initial base training
        )
        
        # Evaluate validation loss
        val_loss = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )
        
        print(f"Epoch {epoch} finished: Train Loss = {train_loss:.4f} | Val Loss = {val_loss:.4f}")
        
        # Check early stopping / save best model state
        early_stop = early_stopping(val_loss, model, optimizer, epoch)
        if early_stop:
            print("Early stopping triggered. Terminating training.")
            break
            
    print("NeuralLaTeX training process completed.")

if __name__ == "__main__":
    main()
