import os
import logging
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

logger = logging.getLogger(__name__)

class MathDataset(Dataset):
    def __init__(self, img_dir, labels_file, vocab, transform=None):
        """
        Args:
            img_dir (str): Path to the directory containing the equation images.
            labels_file (str): Path to the txt file containing filename\\tformula mappings.
            vocab (Vocab): An instance of the Vocab class to tokenize/numericalize LaTeX.
            transform (callable, optional): Transform to apply to the image.
        """
        self.img_dir = img_dir
        self.vocab = vocab
        self.samples = []
        
        # Default transforms: convert to tensor (rescales to [0.0, 1.0])
        # Note: we do not resize here because image sizes can be dynamically padded in the collate function
        if transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                # Normalizing grayscale channel
                transforms.Normalize((0.5,), (0.5,))
            ])
            
        self._load_labels(labels_file)
        
    def _load_labels(self, labels_file):
        if not os.path.exists(labels_file):
            logger.error(f"Labels file not found at {labels_file}")
            raise FileNotFoundError(f"Labels file not found at {labels_file}")
            
        with open(labels_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                img_name = parts[0]
                formula = parts[1]
                
                img_path = os.path.join(self.img_dir, img_name)
                if os.path.exists(img_path):
                    self.samples.append((img_path, formula))
                else:
                    logger.warning(f"Image path {img_path} listed in labels but file does not exist.")
                    
        logger.info(f"Loaded {len(self.samples)} samples from {labels_file}.")
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        img_path, formula = self.samples[idx]
        
        # Load grayscale image
        try:
            image = Image.open(img_path).convert("L")
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {e}")
            raise e
            
        # Apply torchvision image transform
        if self.transform:
            image_tensor = self.transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)
            
        # Numericalize formula
        label_indices = self.vocab.numericalize(formula)
        label_tensor = torch.tensor(label_indices, dtype=torch.long)
        
        return image_tensor, label_tensor
