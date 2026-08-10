import os
import argparse
import yaml
import torch
from PIL import Image
import torchvision.transforms as transforms
from utils.vocab import Vocab
from models.encoder import CNNEncoder
from models.positional import PositionalEncoding2D
from models.decoder import AttnDecoder
from models.seq2seq import NeuralLaTeXSeq2Seq

def parse_args():
    parser = argparse.ArgumentParser(description="NeuralLaTeX Inference Interface")
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to the handwritten math equation image file."
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/best.pth",
        help="Path to the trained model checkpoint weights file (.pth)."
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="config.yaml",
        help="Path to the configuration file (config.yaml)."
    )
    return parser.parse_args()

def preprocess_image(image_path, img_height=64, img_width=256):
    """
    Loads a single image, converts it to grayscale, resizes it to config shape,
    and applies standard tensor normalization mapping.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
        
    image = Image.open(image_path).convert("L")
    
    # Resize and normalize to match training pipeline expectations
    transform = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # Returns shape (1, img_height, img_width)
    img_tensor = transform(image)
    
    # Unsqueeze to add batch dimension: (1, 1, img_height, img_width)
    return img_tensor.unsqueeze(0)

def main():
    args = parse_args()
    
    # 1. Load config settings
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)
        
    img_height = config["data"]["img_height"]
    img_width = config["data"]["img_width"]
    vocab_path = config["data"]["vocab_path"]
    
    # 2. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 3. Load Vocabulary
    vocab = Vocab()
    vocab.load(vocab_path)
    
    # 4. Reconstruct the Seq2Seq Network
    encoder = CNNEncoder(
        in_channels=1,
        channels=config["model"]["encoder_channels"],
        dropout=0.0 # No dropout during inference
    ).to(device)
    
    pos_encoding = PositionalEncoding2D(channels=config["model"]["pos_enc_dim"]).to(device)
    
    decoder = AttnDecoder(
        vocab_size=len(vocab),
        emb_dim=config["model"]["emb_dim"],
        encoder_dim=config["model"]["pos_enc_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        attention_dim=config["model"]["attention_dim"],
        dropout=0.0 # No dropout during inference
    ).to(device)
    
    model = NeuralLaTeXSeq2Seq(encoder, pos_encoding, decoder).to(device)
    
    # 5. Load State Dictionary from Checkpoint
    if not os.path.exists(args.checkpoint_path):
        print(f"ERROR: Model checkpoint not found at '{args.checkpoint_path}'. Make sure you train the model first.")
        return
        
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    
    # 6. Load and Preprocess Image
    try:
        image_tensor = preprocess_image(args.image_path, img_height, img_width).to(device)
    except Exception as e:
        print(f"ERROR: Failed to process image: {e}")
        return
        
    # 7. Run Autoregressive Inference
    with torch.no_grad():
        predictions, _ = model.predict(
            image_tensor,
            max_len=config["data"].get("max_seq_len", 128),
            sos_idx=vocab.SOS_IDX,
            eos_idx=vocab.EOS_IDX
        )
        
    # 8. Decode Predicted Token Indices to LaTeX String
    pred_indices = predictions[0].cpu().numpy()
    predicted_latex = vocab.decode(pred_indices)
    
    print("\n" + "=" * 60)
    print("NeuralLaTeX Transcription Output")
    print("=" * 60)
    print(f"Source Image:   {args.image_path}")
    print(f"Predicted LaTeX: {predicted_latex}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
