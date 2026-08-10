import random
import torch
import torch.nn as nn

class NeuralLaTeXSeq2Seq(nn.Module):
    def __init__(self, encoder, pos_encoding, decoder):
        """
        Unified Seq2Seq module for Handwritten Mathematical Expression Recognition.
        
        Args:
            encoder (CNNEncoder): CNN feature extractor.
            pos_encoding (PositionalEncoding2D): Sinusoidal spatial coordinate encoder.
            decoder (AttnDecoder): Attention-guided LSTM token generator.
        """
        super(NeuralLaTeXSeq2Seq, self).__init__()
        self.encoder = encoder
        self.pos_encoding = pos_encoding
        self.decoder = decoder
        
    def forward(self, images, targets, teacher_forcing_ratio=1.0):
        """
        Args:
            images (Tensor): Batch of raw images, shape (B, 1, H, W)
            targets (Tensor): Ground truth token indices, shape (B, L_target)
            teacher_forcing_ratio (float): Probability of using ground truth token as input for next step.
            
        Returns:
            outputs (Tensor): Logits over vocabulary for each step, shape (B, L_target, vocab_size)
        """
        batch_size = images.size(0)
        target_len = targets.size(1)
        vocab_size = self.decoder.vocab_size
        device = images.device
        
        # 1. Spatial feature extraction & coordinate injection
        features = self.encoder(images)                # (B, C, H_out, W_out)
        features = self.pos_encoding(features)          # (B, C, H_out, W_out)
        
        # 2. Flatten spatial features for attention alignment
        # (B, C, H_out, W_out) -> (B, C, L_v) -> (B, L_v, C)
        B, C, H_out, W_out = features.size()
        encoder_features = features.view(B, C, H_out * W_out).permute(0, 2, 1)
        
        # 3. Initialize decoder state
        h, c = self.decoder.init_hidden(batch_size, device)
        
        # Tensor to store all step logit predictions
        outputs = torch.zeros(batch_size, target_len, vocab_size, device=device)
        
        # The first token is always the start token <SOS>
        decoder_input = targets[:, 0]
        
        # Loop sequentially over targets
        for t in range(1, target_len):
            # Step the decoder LSTM
            logits, h, c, _ = self.decoder.forward_step(
                decoder_input, h, c, encoder_features
            )
            
            # Record output logits at time step t
            outputs[:, t] = logits
            
            # Autoregressive teacher forcing selection
            is_teacher = random.random() < teacher_forcing_ratio
            top_prediction = logits.argmax(dim=-1)
            
            # Set input for next time step
            decoder_input = targets[:, t] if is_teacher else top_prediction
            
        return outputs

    def predict(self, images, max_len=128, sos_idx=2, eos_idx=3):
        """
        Performs pure autoregressive inference (no teacher forcing) for validation or evaluation.
        
        Args:
            images (Tensor): Batch of raw images, shape (B, 1, H, W)
            max_len (int): Upper bound on generated sequence length.
            sos_idx (int): Start of sequence token index (default: 2).
            eos_idx (int): End of sequence token index (default: 3).
            
        Returns:
            predictions (Tensor): Generated token indices, shape (B, max_len)
            attention_maps (Tensor): Generated attention weight maps, shape (B, max_len, L_v)
        """
        batch_size = images.size(0)
        device = images.device
        
        # Feature extraction
        features = self.encoder(images)
        features = self.pos_encoding(features)
        
        # Flatten spatial grid
        B, C, H_out, W_out = features.size()
        L_v = H_out * W_out
        encoder_features = features.view(B, C, L_v).permute(0, 2, 1)
        
        # Initialize decoder state
        h, c = self.decoder.init_hidden(batch_size, device)
        
        # Keep track of generated tokens and attention coordinates
        predictions = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)
        attention_maps = torch.zeros(batch_size, max_len, L_v, device=device)
        
        # Set initial input token as SOS
        decoder_input = torch.full((batch_size,), sos_idx, dtype=torch.long, device=device)
        predictions[:, 0] = sos_idx
        
        # Track active samples that haven't hit EOS yet
        # Once a sample hits EOS, we continue to feed/predict but mask predictions to PAD or just ignore
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        for t in range(1, max_len):
            logits, h, c, attn_weights = self.decoder.forward_step(
                decoder_input, h, c, encoder_features
            )
            
            # Get highest confidence token
            pred_tokens = logits.argmax(dim=-1)
            
            # Store outputs
            predictions[:, t] = pred_tokens
            attention_maps[:, t] = attn_weights
            
            # If all samples hit EOS, we can stop decoding early to optimize inference speed
            finished |= (pred_tokens == eos_idx)
            if finished.all():
                break
                
            decoder_input = pred_tokens
            
        return predictions, attention_maps
