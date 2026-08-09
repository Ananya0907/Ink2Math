import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim=512, decoder_dim=512, attention_dim=256):
        """
        Additive Bahdanau Attention mechanism for HMER.
        
        Args:
            encoder_dim (int): Channel size of the encoder features (C).
            decoder_dim (int): Hidden dimension of the decoder RNN (D).
            attention_dim (int): Internal projection size of attention layers (U).
        """
        super(BahdanauAttention, self).__init__()
        
        self.encoder_proj = nn.Linear(encoder_dim, attention_dim, bias=False)
        self.decoder_proj = nn.Linear(decoder_dim, attention_dim, bias=True)
        self.v_a = nn.Linear(attention_dim, 1, bias=False)
        
    def forward(self, decoder_hidden, encoder_features):
        """
        Args:
            decoder_hidden (Tensor): Previous hidden state of decoder LSTM, shape (B, decoder_dim)
            encoder_features (Tensor): Flattened encoder features, shape (B, L, encoder_dim)
                                       where L = H * W is the number of spatial locations.
                                       
        Returns:
            context_vector (Tensor): Weighted sum of encoder features, shape (B, encoder_dim)
            attention_weights (Tensor): Softmax weights over spatial locations, shape (B, L)
        """
        # Project encoder features: (B, L, encoder_dim) -> (B, L, attention_dim)
        proj_encoder = self.encoder_proj(encoder_features)
        
        # Project decoder hidden state: (B, decoder_dim) -> (B, 1, attention_dim)
        proj_decoder = self.decoder_proj(decoder_hidden).unsqueeze(1)
        
        # Calculate raw energy scores: (B, L, attention_dim)
        # Broadcasting adds proj_decoder to each spatial location
        energy = torch.tanh(proj_encoder + proj_decoder)
        
        # Map energy to a scalar score: (B, L, 1)
        scores = self.v_a(energy).squeeze(-1) # Shape: (B, L)
        
        # Compute alignment probabilities via softmax
        attention_weights = F.softmax(scores, dim=-1) # Shape: (B, L)
        
        # Compute context vector: (B, encoder_dim)
        # weights: (B, 1, L)
        # encoder_features: (B, L, encoder_dim)
        # bmm(weights, features) -> (B, 1, encoder_dim)
        context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_features).squeeze(1)
        
        return context_vector, attention_weights
