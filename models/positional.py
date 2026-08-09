import math
import torch
import torch.nn as nn

class PositionalEncoding2D(nn.Module):
    def __init__(self, channels):
        """
        2D Sinusoidal Positional Encoding for retaining spatial layout in HMER.
        
        Args:
            channels (int): The number of channels in the feature map (must be even).
        """
        super(PositionalEncoding2D, self).__init__()
        if channels % 2 != 0:
            raise ValueError(f"Channel dimension must be even, got {channels}.")
            
        self.channels = channels
        self.d_pos = channels // 2

    def forward(self, x):
        """
        Args:
            x (Tensor): Input feature map of shape (B, C, H, W)
            
        Returns:
            Tensor: Spatially aware feature map of shape (B, C, H, W)
        """
        batch_size, c, h, w = x.size()
        assert c == self.channels, f"Input channel dimension {c} does not match configuration {self.channels}."
        
        device = x.device
        
        # 1. Compute Vertical Positional Encoding (Y-axis)
        # Shape: (h, 1)
        y_coords = torch.arange(h, dtype=torch.float32, device=device).unsqueeze(1)
        
        # Compute horizontal frequency divisors
        # Shape: (d_pos // 2,)
        div_term = torch.exp(
            torch.arange(0, self.d_pos, 2, dtype=torch.float32, device=device) * 
            -(math.log(10000.0) / self.d_pos)
        )
        
        # Shape: (h, d_pos)
        pe_y = torch.zeros(h, self.d_pos, device=device)
        pe_y[:, 0::2] = torch.sin(y_coords * div_term)
        pe_y[:, 1::2] = torch.cos(y_coords * div_term)
        
        # Expand pe_y to (h, w, d_pos)
        pe_y = pe_y.unsqueeze(1).repeat(1, w, 1)
        
        # 2. Compute Horizontal Positional Encoding (X-axis)
        # Shape: (w, 1)
        x_coords = torch.arange(w, dtype=torch.float32, device=device).unsqueeze(1)
        
        # Shape: (w, d_pos)
        pe_x = torch.zeros(w, self.d_pos, device=device)
        pe_x[:, 0::2] = torch.sin(x_coords * div_term)
        pe_x[:, 1::2] = torch.cos(x_coords * div_term)
        
        # Expand pe_x to (h, w, d_pos)
        pe_x = pe_x.unsqueeze(0).repeat(h, 1, 1)
        
        # 3. Concatenate along channel dimension to get (h, w, channels)
        # Shape: (h, w, c)
        pe_2d = torch.cat([pe_y, pe_x], dim=-1)
        
        # Permute to (c, h, w) and expand batch dimension to (1, c, h, w)
        pe_2d = pe_2d.permute(2, 0, 1).unsqueeze(0)
        
        # Add to input tensor (broadcasting handles the batch dimension)
        return x + pe_2d
