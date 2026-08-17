import sys
import os
import torch
import torch.nn as nn
import yaml

# Ensure project root is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.vocab import Vocab
from data.dataloader import get_dataloader
from models.encoder import CNNEncoder
from models.positional import PositionalEncoding2D
from models.decoder import AttnDecoder
from models.seq2seq import NeuralLaTeXSeq2Seq
from training.engine import train_one_epoch, evaluate
from utils.metrics import calculate_batch_metrics
from utils.checkpoint import EarlyStopping, load_checkpoint

def run_phase3_test():
    print("=" * 60)
    print("NeuralLaTeX Phase 3 Integrated Pipeline Test")
    print("=" * 60)
    
    # 1. Load config and vocab
    config_path = "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    vocab_path = config["data"]["vocab_path"]
    vocab = Vocab()
    vocab.load(vocab_path)
    print(f"Loaded vocab containing {len(vocab)} tokens.")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running test on device: {device}")
    
    # 2. Get dataloaders
    print("\nInitializing dataloaders...")
    # Overwrite batch size to a small value for testing
    config["data"]["batch_size"] = 4
    train_loader = get_dataloader("train", config, vocab, shuffle=True)
    val_loader = get_dataloader("val", config, vocab, shuffle=False)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # 3. Instantiate model elements
    encoder = CNNEncoder(in_channels=1, channels=config["model"]["encoder_channels"]).to(device)
    pos_encoding = PositionalEncoding2D(channels=config["model"]["pos_enc_dim"]).to(device)
    decoder = AttnDecoder(
        vocab_size=len(vocab),
        emb_dim=config["model"]["emb_dim"],
        encoder_dim=config["model"]["pos_enc_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        attention_dim=config["model"]["attention_dim"],
        num_layers=1
    ).to(device)
    
    model = NeuralLaTeXSeq2Seq(encoder, pos_encoding, decoder).to(device)
    print("Full Seq2Seq model initialized.")
    
    # 4. Optimizer and Loss Criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.PAD_IDX)
    
    # 5. Test train_one_epoch (one batch check)
    print("\nTesting training step (train_one_epoch)...")
    # Take a small subset or just run one epoch of the small loader
    train_loss = train_one_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        clip_grad=2.0,
        teacher_forcing_ratio=1.0
    )
    print(f"Training epoch loss: {train_loss:.4f}")
    
    # 6. Test evaluate
    print("\nTesting validation step (evaluate)...")
    val_loss, val_metrics = evaluate(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        vocab=vocab
    )
    print(f"Validation loss: {val_loss:.4f}")
    
    # 7. Test metrics computation
    print("\nTesting metrics (Exact Match & Word Error Rate)...")
    # Autoregressively predict a validation batch
    images, targets = next(iter(val_loader))
    images = images.to(device)
    predictions, _ = model.predict(images, max_len=20, sos_idx=vocab.SOS_IDX, eos_idx=vocab.EOS_IDX)
    
    # Decode to strings
    pred_strs = [vocab.decode(pred) for pred in predictions]
    ref_strs = [vocab.decode(ref) for ref in targets]
    
    print(f"Sample prediction: '{pred_strs[0]}'")
    print(f"Sample reference:  '{ref_strs[0]}'")
    
    metrics = calculate_batch_metrics(pred_strs, ref_strs)
    print(f"Batch Metrics: Exact Match = {metrics['exact_match']:.4f}, WER = {metrics['wer']:.4f}")
    
    # 8. Test EarlyStopping & Checkpointing
    print("\nTesting checkpointing and early stopping...")
    checkpoint_dir = "test_checkpoints"
    early_stopping = EarlyStopping(patience=3, checkpoint_dir=checkpoint_dir)
    
    # Trigger first call (should save best.pth and last.pth)
    stop = early_stopping(val_loss=val_loss, model=model, optimizer=optimizer, epoch=1)
    print(f"Epoch 1 early stop triggered: {stop}")
    assert os.path.exists(os.path.join(checkpoint_dir, "best.pth")), "best.pth checkpoint was not saved!"
    assert os.path.exists(os.path.join(checkpoint_dir, "last.pth")), "last.pth checkpoint was not saved!"
    
    # Test loading state dict
    print("Verifying checkpoint loader...")
    checkpoint = load_checkpoint(os.path.join(checkpoint_dir, "best.pth"), model, optimizer, device=device)
    print(f"Successfully loaded checkpoint state from best.pth (Epoch {checkpoint['epoch']}).")
    
    # Clean up test checkpoints
    os.remove(os.path.join(checkpoint_dir, "best.pth"))
    os.remove(os.path.join(checkpoint_dir, "last.pth"))
    os.rmdir(checkpoint_dir)
    print("Cleaned up temporary checkpoint files.")
    
    print("\n" + "=" * 60)
    print("ALL INTEGRATED PIPELINE TESTS PASSED!")
    print("=" * 60)

if __name__ == "__main__":
    run_phase3_test()
