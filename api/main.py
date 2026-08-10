import os
import io
import yaml
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torchvision.transforms as transforms

from utils.vocab import Vocab
from models.encoder import CNNEncoder
from models.positional import PositionalEncoding2D
from models.decoder import AttnDecoder
from models.seq2seq import NeuralLaTeXSeq2Seq

# Initialize FastAPI App
app = FastAPI(
    title="NeuralLaTeX API",
    description="REST API for Handwritten Mathematical Expression Recognition",
    version="1.0.0"
)

# Enable CORS for frontend applications
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Global variables for model resources
model = None
vocab = None
config = None
device = None

@app.on_event("startup")
def startup_event():
    """
    Instantiates the model layers and loads weight parameters from best checkpoint on startup.
    """
    global model, vocab, config, device
    
    # 1. Load config
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file config.yaml not found.")
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    # 2. Setup Device
    device = torch.device(config["training"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    
    # 3. Load Vocabulary
    vocab_path = config["data"]["vocab_path"]
    vocab = Vocab()
    vocab.load(vocab_path)
    
    # 4. Instantiate model components
    encoder = CNNEncoder(
        in_channels=1,
        channels=config["model"]["encoder_channels"],
        dropout=0.0
    ).to(device)
    
    pos_encoding = PositionalEncoding2D(channels=config["model"]["pos_enc_dim"]).to(device)
    
    decoder = AttnDecoder(
        vocab_size=len(vocab),
        emb_dim=config["model"]["emb_dim"],
        encoder_dim=config["model"]["pos_enc_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        attention_dim=config["model"]["attention_dim"],
        dropout=0.0
    ).to(device)
    
    model = NeuralLaTeXSeq2Seq(encoder, pos_encoding, decoder).to(device)
    
    # 5. Load Checkpoint
    checkpoint_path = os.path.join(config["training"]["checkpoint_dir"], "best.pth")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        print(f"Loaded NeuralLaTeX model from checkpoint {checkpoint_path} (epoch {checkpoint['epoch']})")
    else:
        # Fallback to last.pth if best.pth is not found
        fallback_path = os.path.join(config["training"]["checkpoint_dir"], "last.pth")
        if os.path.exists(fallback_path):
            checkpoint = torch.load(fallback_path, map_location=device)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            print(f"Loaded NeuralLaTeX model from fallback checkpoint {fallback_path}")
        else:
            # Issue warning if no checkpoints found (useful for container startup checks before training)
            print(f"WARNING: Checkpoint weights not found at '{checkpoint_path}'. API running with uninitialized weights.")
            model.eval()

@app.get("/")
def read_root():
    return {
        "status": "healthy",
        "app": "NeuralLaTeX API",
        "device": str(device) if device else "uninitialized"
    }

@app.post("/predict")
async def predict_equation(file: UploadFile = File(...)):
    """
    Accepts an uploaded image file of a handwritten equation, preprocesses it,
    performs autoregressive sequence inference, and returns the transcribed LaTeX string.
    """
    global model, vocab, config, device
    
    if model is None or vocab is None or config is None:
        raise HTTPException(status_code=503, detail="Model assets are still loading or uninitialized.")
        
    # Verify file content type is an image
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
        
    try:
        # Read image bytes in memory
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("L")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")
        
    # Preprocess image to match training sizes
    img_height = config["data"]["img_height"]
    img_width = config["data"]["img_width"]
    
    transform = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # Run preprocessing and push to device
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Run sequence inference
    with torch.no_grad():
        predictions, _ = model.predict(
            image_tensor,
            max_len=config["data"].get("max_seq_len", 128),
            sos_idx=vocab.SOS_IDX,
            eos_idx=vocab.EOS_IDX
        )
        
    # Decode sequence indexes to LaTeX characters
    pred_indices = predictions[0].cpu().numpy()
    predicted_latex = vocab.decode(pred_indices)
    
    return {"latex": predicted_latex}
