import sys
import os
# Ensure project root is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
from PIL import Image
import torchvision.transforms as transforms
from utils.vocab import Vocab
from models.encoder import CNNEncoder
from models.positional import PositionalEncoding2D
from models.decoder import AttnDecoder
from models.seq2seq import NeuralLaTeXSeq2Seq

def test_all():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab()
    vocab.load(config["data"]["vocab_path"])
    
    encoder = CNNEncoder(in_channels=1, channels=config["model"]["encoder_channels"]).to(device)
    pos_encoding = PositionalEncoding2D(channels=config["model"]["pos_enc_dim"]).to(device)
    decoder = AttnDecoder(
        vocab_size=len(vocab),
        emb_dim=config["model"]["emb_dim"],
        encoder_dim=config["model"]["pos_enc_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        attention_dim=config["model"]["attention_dim"]
    ).to(device)
    
    model = NeuralLaTeXSeq2Seq(encoder, pos_encoding, decoder).to(device)
    checkpoint = torch.load("checkpoints/best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    
    # Load labels
    labels = {}
    with open("data/raw/val_labels.txt", "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                labels[parts[0]] = parts[1]
                
    transform = transforms.Compose([
        transforms.Resize((64, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    print(f"{'Image':<15} | {'Ground Truth':<35} | {'Prediction':<35}")
    print("-" * 90)
    for img_name, gt in sorted(labels.items()):
        img_path = os.path.join("data/raw/val_images", img_name)
        img = Image.open(img_path).convert("L")
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            predictions, _ = model.predict(img_tensor, sos_idx=vocab.SOS_IDX, eos_idx=vocab.EOS_IDX)
            
        pred_idx = predictions[0].cpu().numpy()
        pred_str = vocab.decode(pred_idx)
        print(f"{img_name:<15} | {gt:<35} | {pred_str:<35}")

if __name__ == "__main__":
    test_all()
