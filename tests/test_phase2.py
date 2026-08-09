import sys
import os
import torch

# Ensure project root is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.encoder import CNNEncoder
from models.positional import PositionalEncoding2D
from models.decoder import AttnDecoder

def run_sanity_test():
    print("=" * 60)
    print("NeuralLaTeX Phase 2 Sanity Shape Test")
    print("=" * 60)
    
    # 1. Hyperparameters config matching config.yaml
    batch_size = 4
    img_height = 64
    img_width = 256
    vocab_size = 50  # Mock vocabulary size
    
    emb_dim = 256
    encoder_dim = 512
    hidden_dim = 512
    attention_dim = 256
    num_layers = 1
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running test on device: {device}")
    
    # 2. Instantiate modules
    encoder = CNNEncoder(in_channels=1, channels=[64, 128, 256, 512]).to(device)
    pos_encoding = PositionalEncoding2D(channels=encoder_dim).to(device)
    decoder = AttnDecoder(
        vocab_size=vocab_size,
        emb_dim=emb_dim,
        encoder_dim=encoder_dim,
        hidden_dim=hidden_dim,
        attention_dim=attention_dim,
        num_layers=num_layers
    ).to(device)
    
    print("\nModules instantiated successfully.")
    
    # 3. Create dummy input tensor batch: (B, C, H, W)
    dummy_images = torch.randn(batch_size, 1, img_height, img_width, device=device)
    print(f"Input batch shape: {dummy_images.shape}")
    
    # 4. Run Encoder forward
    features = encoder(dummy_images)
    print(f"CNN features shape: {features.shape} (Expected: [B, {encoder_dim}, H_out, W_out])")
    assert features.shape == (batch_size, encoder_dim, img_height // 8, img_width // 8), "Encoder shape mismatch!"
    
    # 5. Apply Positional Encoding
    features_pe = pos_encoding(features)
    print(f"Positional encoded features shape: {features_pe.shape} (Expected: same as CNN features)")
    assert features_pe.shape == features.shape, "Positional encoding shape changed features shape!"
    
    # 6. Flatten spatial dimensions for attention context computation: (B, C, H, W) -> (B, H*W, C)
    B, C, H, W = features_pe.size()
    encoder_features_flat = features_pe.view(B, C, H * W).permute(0, 2, 1) # Shape: (B, L, C)
    print(f"Flattened encoder features shape: {encoder_features_flat.shape} (Expected: [B, L={H*W}, {encoder_dim}])")
    assert encoder_features_flat.shape == (batch_size, H * W, encoder_dim), "Flattening shape mismatch!"
    
    # 7. Initialize decoder hidden state
    h_0, c_0 = decoder.init_hidden(batch_size, device)
    print(f"Initial hidden state shape: {h_0.shape} (Expected: [num_layers*2, B, hidden_dim])")
    print(f"Initial cell state shape: {c_0.shape}")
    assert h_0.shape == (num_layers * 2, batch_size, hidden_dim), "Hidden state shape mismatch!"
    
    # 8. Define dummy previous tokens (e.g. SOS index)
    y_prev = torch.randint(0, vocab_size, (batch_size,), dtype=torch.long, device=device)
    print(f"y_prev (target tokens) shape: {y_prev.shape} (Expected: [B])")
    
    # 9. Step Decoder
    logits, h_1, c_1, attn_weights = decoder.forward_step(
        y_prev=y_prev,
        h_prev=h_0,
        c_prev=c_0,
        encoder_features=encoder_features_flat
    )
    
    print("\nDecoding step executed successfully:")
    print(f" - Output Logits shape: {logits.shape} (Expected: [B, vocab_size={vocab_size}])")
    print(f" - Next Hidden state shape: {h_1.shape} (Expected: [num_layers*2, B, hidden_dim])")
    print(f" - Next Cell state shape: {c_1.shape}")
    print(f" - Attention weights shape: {attn_weights.shape} (Expected: [B, L={H*W}])")
    
    assert logits.shape == (batch_size, vocab_size), "Output logits shape mismatch!"
    assert h_1.shape == (num_layers * 2, batch_size, hidden_dim), "Output hidden shape mismatch!"
    assert attn_weights.shape == (batch_size, H * W), "Attention weights shape mismatch!"
    
    print("\n" + "=" * 60)
    print("ALL SANITY CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    run_sanity_test()
