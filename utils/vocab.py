import os
import re
import json
import logging

logger = logging.getLogger(__name__)

# Tokenization regex for parsing LaTeX expressions
# 1. Backslash commands: e.g., \frac, \alpha, \sum
# 2. Backslash spacing commands: \, , \; , \!
# 3. Structural curly brackets: { }
# 4. Math operators/modifiers: _ ^
# 5. Individual alphanumeric characters or numbers
# 6. Fallback non-whitespace characters (like =, +, -, etc.)
TOKEN_REGEX = re.compile(r"\\[a-zA-Z]+|\\,|\\;|\\!|[{}]|[_^]|[a-zA-Z0-9]|[^\s\w]")

class Vocab:
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    SOS_TOKEN = "<SOS>"
    EOS_TOKEN = "<EOS>"
    
    PAD_IDX = 0
    UNK_IDX = 1
    SOS_IDX = 2
    EOS_IDX = 3

    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self._add_special_tokens()
        
    def _add_special_tokens(self):
        self.add_token(self.PAD_TOKEN)
        self.add_token(self.UNK_TOKEN)
        self.add_token(self.SOS_TOKEN)
        self.add_token(self.EOS_TOKEN)
        
    def add_token(self, token):
        if token not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[token] = idx
            self.idx2word[idx] = token
            return idx
        return self.word2idx[token]
        
    def __len__(self):
        return len(self.word2idx)
        
    @staticmethod
    def tokenize(formula):
        """
        Tokenizes a LaTeX equation string into a list of constituent tokens.
        """
        # Find all matches using the regex pattern
        tokens = TOKEN_REGEX.findall(formula)
        return tokens
        
    def build_vocab(self, label_files):
        """
        Builds the vocabulary from one or more label files.
        Each line in the label file is expected to be in the format: image_name\tlatex_formula
        """
        for filepath in label_files:
            if not os.path.exists(filepath):
                logger.warning(f"Label file {filepath} not found. Skipping.")
                continue
                
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 2:
                        continue
                    formula = parts[1]
                    tokens = self.tokenize(formula)
                    for token in tokens:
                        self.add_token(token)
                        
        logger.info(f"Built vocabulary containing {len(self)} unique tokens (including specials).")
        
    def numericalize(self, formula):
        """
        Converts a LaTeX formula string into a list of token indices wrapped with SOS and EOS.
        """
        tokens = self.tokenize(formula)
        indices = [self.SOS_IDX]
        for token in tokens:
            indices.append(self.word2idx.get(token, self.UNK_IDX))
        indices.append(self.EOS_IDX)
        return indices
        
    def decode(self, indices):
        """
        Converts a list of token indices back into a space-joined LaTeX formula string,
        stopping at EOS and skipping PAD/SOS.
        """
        tokens = []
        for idx in indices:
            # Handle PyTorch tensor scalar if passed
            if hasattr(idx, 'item'):
                idx = idx.item()
                
            token = self.idx2word.get(idx, self.UNK_TOKEN)
            
            if token == self.EOS_TOKEN:
                break
            if token in (self.PAD_TOKEN, self.SOS_TOKEN):
                continue
            tokens.append(token)
            
        return " ".join(tokens)
        
    def save(self, filepath):
        """
        Saves the word2idx mapping as a JSON file.
        """
        # Create directories if they do not exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f, ensure_ascii=False, indent=4)
        logger.info(f"Saved vocabulary to {filepath}")
            
    def load(self, filepath):
        """
        Loads the vocabulary from a saved JSON file.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Vocabulary file not found at {filepath}")
            
        with open(filepath, "r", encoding="utf-8") as f:
            self.word2idx = json.load(f)
            
        # Rebuild the reverse mapping
        self.idx2word = {int(idx): token for token, idx in self.word2idx.items()}
        # Ensure keys in idx2word are integers
        self.word2idx = {token: int(idx) for token, idx in self.word2idx.items()}
        logger.info(f"Loaded vocabulary with {len(self)} tokens from {filepath}")

if __name__ == "__main__":
    # If run directly, read config and scaffold vocabulary based on training labels
    import yaml
    
    config_path = "config.yaml"
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        vocab_path = config["data"]["vocab_path"]
        raw_dir = config["data"]["raw_dir"]
    else:
        vocab_path = "utils/vocab.json"
        raw_dir = "data/raw"
        
    train_labels = os.path.join(raw_dir, "train_labels.txt")
    val_labels = os.path.join(raw_dir, "val_labels.txt")
    
    vocab = Vocab()
    logging.basicConfig(level=logging.INFO)
    vocab.build_vocab([train_labels, val_labels])
    vocab.save(vocab_path)
