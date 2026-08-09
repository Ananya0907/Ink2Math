import torch
import torch.nn as nn

class CNNEncoder(nn.Module):
    def __init__(self, in_channels=1, channels=[64, 128, 256, 512], dropout=0.2):
        """
        CNN Encoder for extracting 2D spatial features from formula images.
        
        Args:
            in_channels (int): Number of channels in the input image (default: 1 for grayscale).
            channels (list): Output channels for each level of the CNN backbone.
            dropout (float): Dropout probability for regularization.
        """
        super(CNNEncoder, self).__init__()
        
        # Ensure we have at least 4 channels defined
        assert len(channels) >= 4, "Channels list must contain at least 4 elements."
        
        c0, c1, c2, c3 = channels[0], channels[1], channels[2], channels[3]
        
        # Layer 1: Conv -> BN -> ReLU -> MaxPool (downsample by 2)
        self.conv1 = nn.Conv2d(in_channels, c0, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(c0)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # (H/2, W/2)
        
        # Layer 2: Conv -> BN -> ReLU -> MaxPool (downsample by 2)
        self.conv2 = nn.Conv2d(c0, c1, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(c1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # (H/4, W/4)
        
        # Layer 3: Conv -> BN -> ReLU
        self.conv3 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(c2)
        self.relu3 = nn.ReLU(inplace=True)
        
        # Layer 4: Conv -> BN -> ReLU -> Asymmetric MaxPool (reduces height only)
        self.conv4 = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(c2)
        self.relu4 = nn.ReLU(inplace=True)
        # Kernel (2,1) reduces height, keeps width
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # (H/8, W/4)
        
        # Layer 5: Conv -> BN -> ReLU -> Asymmetric MaxPool (reduces width only)
        self.conv5 = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(c3)
        self.relu5 = nn.ReLU(inplace=True)
        # Kernel (1,2) keeps height, reduces width
        self.pool4 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))  # (H/8, W/8)
        
        # Layer 6: Final Refinement Conv -> BN -> ReLU
        self.conv6 = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(c3)
        self.relu6 = nn.ReLU(inplace=True)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Args:
            x (Tensor): Input image tensor of shape (B, C_in, H, W)
            
        Returns:
            features (Tensor): Output 2D spatial feature map of shape (B, C_out, H/8, W/8)
        """
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # Block 3 & 4 (Asymmetric Height Downsampling)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.pool3(x)
        
        # Block 5 & 6 (Asymmetric Width Downsampling)
        x = self.conv5(x)
        x = self.bn5(x)
        x = self.relu5(x)
        x = self.pool4(x)
        
        x = self.conv6(x)
        x = self.bn6(x)
        x = self.relu6(x)
        
        # Regularization
        x = self.dropout(x)
        
        return x
