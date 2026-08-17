import sys
import os
# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
import torchvision.transforms as transforms
from PIL import Image
from utils.data_downloader import generate_dummy_image
from utils.vocab import Vocab
from models.encoder import CNNEncoder
from models.positional import PositionalEncoding2D
from models.decoder import AttnDecoder
from models.seq2seq import NeuralLaTeXSeq2Seq

def test_single():
    # 1. Generate a clean image of the quadratic formula
    formula = "x = \\frac{ - b \\pm \\sqrt{ b ^ 2 - 4 a c } }{ 2 a }"
    temp_img_path = "tests/temp_quadratic.png"
    print(f"Generating clean synthetic image for: '{formula}'...")
    generate_dummy_image(formula, temp_img_path)
    
    # 2. Load configurations and model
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
    
    # 3. Preprocess and run inference
    transform = transforms.Compose([
        transforms.Resize((64, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    img = Image.open(temp_img_path).convert("L")
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        predictions, _ = model.predict(img_tensor, sos_idx=vocab.SOS_IDX, eos_idx=vocab.EOS_IDX)
        
    pred_idx = predictions[0].cpu().numpy()
    pred_str = vocab.decode(pred_idx)
    
    print("\n" + "=" * 60)
    print("Single Equation Diagnostic Verification")
    print("=" * 60)
    print(f"Target Formula:  {formula}")
    print(f"Predicted LaTeX: {pred_str}")
    print("=" * 60)
    
    # Clean up
    if os.path.exists(temp_img_path):
        os.remove(temp_img_path)

if __name__ == "__main__":
    test_single()
