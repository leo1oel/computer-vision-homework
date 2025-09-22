# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class ResidualBlock(nn.Module):
    """Residual block with skip connection"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Skip connection
        self.skip = nn.Sequential()
        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        residual = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out


class AttentionGate(nn.Module):
    """Attention gate for skip connections"""

    def __init__(self, F_g, F_l, F_int):
        super().__init__()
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


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels, use_residual=False):
        super().__init__()
        if use_residual:
            self.maxpool_conv = nn.Sequential(
                nn.MaxPool2d(2), ResidualBlock(in_channels, out_channels)
            )
        else:
            self.maxpool_conv = nn.Sequential(
                nn.MaxPool2d(2), DoubleConv(in_channels, out_channels)
            )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv with optional attention"""

    def __init__(self, in_channels, out_channels, bilinear=True, use_attention=False):
        super().__init__()
        self.use_attention = use_attention

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels)

        if use_attention:
            self.attention = AttentionGate(
                in_channels // 2, out_channels, out_channels // 2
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

        # Apply attention if enabled
        if self.use_attention:
            x2 = self.attention(x1, x2)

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
    def __init__(self, n_channels, n_classes, bilinear=False, base_c=64):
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
        self.inc = DoubleConv(n_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1  # factor for ConvTranspose2d output channels
        self.down4 = Down(base_c * 8, base_c * 16 // factor)  # Bottleneck

        # Decoder
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.outc = OutConv(base_c, n_classes)

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)  # (N, base_c, H, W)
        x2 = self.down1(x1)  # (N, base_c*2, H/2, W/2)
        x3 = self.down2(x2)  # (N, base_c*4, H/4, W/4)
        x4 = self.down3(x3)  # (N, base_c*8, H/8, W/8)
        x5 = self.down4(x4)  # (N, base_c*16 // factor, H/16, W/16) -> Bottleneck

        # Decoder path with skip connections
        x = self.up1(x5, x4)  # Input to Up: (x_upsampled, x_skip_connection)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)  # (N, n_classes, H, W)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ImprovedUNet(nn.Module):
    """Improved UNet with residual connections, attention gates, and better feature extraction"""

    def __init__(
        self,
        n_channels,
        n_classes,
        bilinear=False,
        base_c=64,
        use_attention=True,
        use_residual=True,
    ):
        super(ImprovedUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_attention = use_attention
        self.use_residual = use_residual

        # Encoder with residual blocks
        if use_residual:
            self.inc = ResidualBlock(n_channels, base_c)
        else:
            self.inc = DoubleConv(n_channels, base_c)

        self.down1 = Down(base_c, base_c * 2, use_residual)
        self.down2 = Down(base_c * 2, base_c * 4, use_residual)
        self.down3 = Down(base_c * 4, base_c * 8, use_residual)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor, use_residual)

        # Decoder with attention gates
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear, use_attention)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear, use_attention)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear, use_attention)
        self.up4 = Up(base_c * 2, base_c, bilinear, use_attention)

        # Output with dropout for regularization
        self.dropout = nn.Dropout2d(0.1)
        self.outc = OutConv(base_c, n_classes)

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder path with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.dropout(x)
        logits = self.outc(x)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class DeepLabV3Plus(nn.Module):
    """Simplified DeepLabV3+ implementation for better performance"""

    def __init__(self, n_channels, n_classes, backbone_channels=256):
        super(DeepLabV3Plus, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Encoder (simplified ResNet-like backbone)
        self.conv1 = nn.Sequential(
            nn.Conv2d(n_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=1, dilation=2)

        # ASPP (Atrous Spatial Pyramid Pooling)
        self.aspp = ASPP(512, backbone_channels)

        # Decoder
        self.decoder = Decoder(backbone_channels, 64, n_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1, dilation=1):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        # Encoder
        x = self.conv1(x)  # 1/4
        low_level_feat = self.layer1(x)  # 1/4
        x = self.layer2(low_level_feat)  # 1/8
        x = self.layer3(x)  # 1/16
        x = self.layer4(x)  # 1/16

        # ASPP
        x = self.aspp(x)

        # Decoder
        x = self.decoder(x, low_level_feat)

        return x

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""

    def __init__(self, in_channels, out_channels):
        super(ASPP, self).__init__()

        # Different dilation rates
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, 3, padding=12, dilation=12, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, 3, padding=18, dilation=18, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Global average pooling
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Final convolution
        self.conv_final = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x.shape[2:], mode="bilinear", align_corners=True)

        x = torch.cat([x1, x2, x3, x4, x5], dim=1)
        x = self.conv_final(x)

        return x


class Decoder(nn.Module):
    """Decoder for DeepLabV3+"""

    def __init__(self, backbone_channels, low_level_channels, num_classes):
        super(Decoder, self).__init__()

        # Low-level feature processing
        self.conv_low = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Conv2d(backbone_channels + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1),
        )

    def forward(self, x, low_level_feat):
        # Upsample backbone features
        x = F.interpolate(
            x, size=low_level_feat.shape[2:], mode="bilinear", align_corners=True
        )

        # Process low-level features
        low_level_feat = self.conv_low(low_level_feat)

        # Concatenate and classify
        x = torch.cat([x, low_level_feat], dim=1)
        x = self.classifier(x)

        # Upsample to original resolution
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=True)

        return x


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
