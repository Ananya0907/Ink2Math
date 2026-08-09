import torch
import torch.nn as nn
from models.attention import BahdanauAttention

class AttnDecoder(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, encoder_dim=512, hidden_dim=512, attention_dim=256, num_layers=1, dropout=0.2):
        """
        Attention-guided Bi-directional LSTM Decoder.
        
        Args:
            vocab_size (int): Size of the LaTeX token vocabulary.
            emb_dim (int): Dimension of target token embeddings.
            encoder_dim (int): Channel size of the encoder features.
            hidden_dim (int): Hidden size of each direction in the LSTM.
            attention_dim (int): Latent projection size for attention calculation.
            num_layers (int): Number of recurrent layers in LSTM (default: 1).
            dropout (float): Dropout probability for regularization.
        """
        super(AttnDecoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Token embedding layer
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        
        # Attention mechanism
        # The query state is the combined forward and backward LSTM states (size hidden_dim)
        self.attention = BahdanauAttention(
            encoder_dim=encoder_dim,
            decoder_dim=hidden_dim,
            attention_dim=attention_dim
        )
        
        # Recurrent layer: LSTM with bidirectional=True
        # Inputs at each step: concatenated token embedding and spatial context vector
        self.lstm = nn.LSTM(
            input_size=emb_dim + encoder_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True
        )
        
        # Fully connected projection layer to map bidirectional states to vocabulary
        # bidirectional=True concatenates forward and backward states: hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward_step(self, y_prev, h_prev, c_prev, encoder_features):
        """
        Runs a single decoding step.
        
        Args:
            y_prev (Tensor): Previous target token indices, shape (B,)
            h_prev (Tensor): Previous hidden states, shape (num_layers * 2, B, hidden_dim)
            c_prev (Tensor): Previous cell states, shape (num_layers * 2, B, hidden_dim)
            encoder_features (Tensor): Spatially aware encoder features, shape (B, L, encoder_dim)
            
        Returns:
            logits (Tensor): Predicted token probabilities, shape (B, vocab_size)
            h_next (Tensor): Updated hidden states, shape (num_layers * 2, B, hidden_dim)
            c_next (Tensor): Updated cell states, shape (num_layers * 2, B, hidden_dim)
            attn_weights (Tensor): Spatial attention alignments, shape (B, L)
        """
        # 1. Embed target token: (B,) -> (B, emb_dim)
        embedded = self.embedding(y_prev)
        
        # 2. Extract query state for attention calculation
        # Combine the last layer's forward and backward hidden states
        # h_prev shape: (num_layers * 2, B, hidden_dim)
        # We sum the last layer's forward (-2) and backward (-1) hidden states
        h_query = h_prev[-2] + h_prev[-1]  # Shape: (B, hidden_dim)
        
        # 3. Compute Attention Context
        # context shape: (B, encoder_dim), weights shape: (B, L)
        context, attn_weights = self.attention(h_query, encoder_features)
        
        # 4. Concatenate embedding and context: (B, emb_dim + encoder_dim)
        lstm_input = torch.cat([embedded, context], dim=-1).unsqueeze(1) # Shape: (B, 1, emb_dim + encoder_dim)
        
        # 5. Step the bidirectional LSTM
        # out shape: (B, 1, hidden_dim * 2)
        out, (h_next, c_next) = self.lstm(lstm_input, (h_prev, c_prev))
        
        # 6. Project to vocabulary logits
        out = out.squeeze(1) # Shape: (B, hidden_dim * 2)
        out = self.dropout(out)
        logits = self.fc(out) # Shape: (B, vocab_size)
        
        return logits, h_next, c_next, attn_weights

    def init_hidden(self, batch_size, device):
        """
        Initializes zero hidden and cell states for the bidirectional LSTM.
        
        Returns:
            h_0 (Tensor): Initial hidden states, shape (num_layers * 2, batch_size, hidden_dim)
            c_0 (Tensor): Initial cell states, shape (num_layers * 2, batch_size, hidden_dim)
        """
        h_0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_dim, device=device)
        c_0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_dim, device=device)
        return h_0, c_0
