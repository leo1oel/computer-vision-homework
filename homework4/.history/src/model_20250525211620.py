# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class AttentionBlock(nn.Module):
    """Attention block for feature refinement"""

    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None, dropout_rate=0.1):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
        )
        self.residual = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        return self.double_conv(x) + self.residual(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels, dropout_rate=0.1):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True, dropout_rate=0.1):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(
                in_channels, out_channels, in_channels // 2, dropout_rate=dropout_rate
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate)

        self.attention = AttentionBlock(
            F_g=in_channels // 2, F_l=in_channels // 2, F_int=in_channels // 4
        )

    def forward(self, x1, x2):
        """
        Args:
            x1: feature map from the upsampling path (higher resolution)
            x2: feature map from the skip connection (lower resolution, to be concatenated)
        """
        x1 = self.up(x1)

        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        # Pad x1 to match x2's dimensions
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        # Apply attention before concatenation
        x2 = self.attention(x1, x2)

        # Ensure x1 and x2 have the same number of channels before concatenation
        if x1.size(1) != x2.size(1):
            x1 = F.interpolate(
                x1, size=x2.shape[2:], mode="bilinear", align_corners=True
            )

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Output convolution layer"""

    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self, n_channels, n_classes, bilinear=False, base_c=32, dropout_rate=0.1
    ):
        """
        U-Net model for semantic segmentation.
        Args:
            n_channels (int): Number of input image channels (e.g., 3 for RGB).
            n_classes (int): Number of output classes.
            bilinear (bool): Whether to use bilinear upsampling or transposed convolutions.
                             Transposed convolutions are learnable, bilinear is fixed.
            base_c (int): Number of channels in the first convolutional layer.
                          Subsequent layers will have multiples of this.
        """
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # Encoder
        self.inc = DoubleConv(n_channels, base_c, dropout_rate=dropout_rate)
        self.down1 = Down(base_c, base_c * 2, dropout_rate=dropout_rate)
        self.down2 = Down(base_c * 2, base_c * 4, dropout_rate=dropout_rate)
        self.down3 = Down(base_c * 4, base_c * 8, dropout_rate=dropout_rate)
        factor = 2 if bilinear else 1  # factor for ConvTranspose2d output channels
        self.down4 = Down(
            base_c * 8, base_c * 16 // factor, dropout_rate=dropout_rate
        )  # Bottleneck

        # Decoder
        self.up1 = Up(
            base_c * 16, base_c * 8 // factor, bilinear, dropout_rate=dropout_rate
        )
        self.up2 = Up(
            base_c * 8, base_c * 4 // factor, bilinear, dropout_rate=dropout_rate
        )
        self.up3 = Up(
            base_c * 4, base_c * 2 // factor, bilinear, dropout_rate=dropout_rate
        )
        self.up4 = Up(base_c * 2, base_c, bilinear, dropout_rate=dropout_rate)
        self.outc = OutConv(base_c, n_classes)

        # Enable gradient checkpointing for memory efficiency
        self.use_checkpointing = True

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)  # (N, base_c, H, W)
        x2 = self.down1(x1)  # (N, base_c*2, H/2, W/2)
        x3 = self.down2(x2)  # (N, base_c*4, H/4, W/4)
        x4 = self.down3(x3)  # (N, base_c*8, H/8, W/8)

        if self.use_checkpointing:
            # Use non-reentrant checkpointing for better memory efficiency
            x5 = checkpoint(self.down4, x4, use_reentrant=False)
            x = checkpoint(self.up1, x5, x4, use_reentrant=False)
            x = checkpoint(self.up2, x, x3, use_reentrant=False)
            x = checkpoint(self.up3, x, x2, use_reentrant=False)
            x = checkpoint(self.up4, x, x1, use_reentrant=False)
        else:
            x5 = self.down4(x4)  # (N, base_c*16 // factor, H/16, W/16) -> Bottleneck
            x = self.up1(x5, x4)
            x = self.up2(x, x3)
            x = self.up3(x, x2)
            x = self.up4(x, x1)

        logits = self.outc(x)  # (N, n_classes, H, W)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # --- Configuration for example ---
    # These should match the output of your DataLoader
    IMG_HEIGHT = 256
    IMG_WIDTH = 512
    N_CHANNELS = 3  # RGB images

    # This should match CityscapesDataset.NUM_CLASSES if you are using it directly
    # Or, if your loss function uses ignore_index for label 255, and your labels are 0-18,
    # then n_classes would be 19..
    N_CLASSES = 19

    BATCH_SIZE = 2

    # --- Create a dummy input tensor ---
    # This simulates a batch of images from your DataLoader
    dummy_input = torch.randn(BATCH_SIZE, N_CHANNELS, IMG_HEIGHT, IMG_WIDTH)
    print(f"Dummy input shape: {dummy_input.shape}")

    # --- Initialize the U-Net model ---
    # You can choose bilinear=True for potentially faster training/inference but less learnable upsampling
    # bilinear=False uses ConvTranspose2d which has learnable parameters.
    model = UNet(n_channels=N_CHANNELS, n_classes=N_CLASSES, bilinear=False, base_c=64)
    print("U-Net model initialized.")
    print(f"Model has {model.count_parameters():,} trainable parameters.")

    # --- Perform a forward pass ---
    try:
        with torch.no_grad():  # No need to compute gradients for this test
            output_logits = model(dummy_input)
        print(
            f"Output logits shape: {output_logits.shape}"
        )  # Expected: [BATCH_SIZE, N_CLASSES, IMG_HEIGHT, IMG_WIDTH]

        # Check if the output dimensions match the input spatial dimensions
        assert output_logits.shape[0] == BATCH_SIZE
        assert output_logits.shape[1] == N_CLASSES
        assert output_logits.shape[2] == IMG_HEIGHT
        assert output_logits.shape[3] == IMG_WIDTH
        print("Forward pass successful and output shape is correct.")

        # --- Example of getting predicted class labels ---
        # The output_logits are raw scores. To get class predictions, you'd typically apply argmax.
        # predicted_classes = torch.argmax(output_logits, dim=1) # (BATCH_SIZE, IMG_HEIGHT, IMG_WIDTH)
        # print(f"Predicted classes shape after argmax: {predicted_classes.shape}")

    except Exception as e:
        print(f"An error occurred during the forward pass: {e}")
        import traceback

        traceback.print_exc()

    # --- Test with bilinear upsampling ---
    print("\n--- Testing with bilinear upsampling ---")
    model_bilinear = UNet(
        n_channels=N_CHANNELS, n_classes=N_CLASSES, bilinear=True, base_c=32
    )  # smaller base_c for variety
    print("U-Net (bilinear) model initialized.")
    print(
        f"Model (bilinear) has {model_bilinear.count_parameters():,} trainable parameters."
    )
    try:
        with torch.no_grad():
            output_logits_bilinear = model_bilinear(dummy_input)
        print(f"Output logits shape (bilinear): {output_logits_bilinear.shape}")
        assert output_logits_bilinear.shape == (
            BATCH_SIZE,
            N_CLASSES,
            IMG_HEIGHT,
            IMG_WIDTH,
        )
        print("Forward pass (bilinear) successful.")
    except Exception as e:
        print(f"An error occurred during the forward pass (bilinear): {e}")
