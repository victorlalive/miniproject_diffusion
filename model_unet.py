import torch
import torch.nn as nn
import torch.nn.functional as F

from model_conditional import NoiseEmbedding, ResidualBlock   # we reuse the conditional blocks as they are


class UNet(nn.Module):
    """
    Same building blocks as model_conditional.Model, but the image is processed at 3 resolutions:
    32x32 -> 16x16 -> 8x8 -> 16x16 -> 32x32.
    At 8x8, a 3x3 conv covers ~1/4 of the image, so the network can "see" the global shape.
    Skip connections (concatenation) bring back the fine details lost by the pooling.
    """
    def __init__(self, image_channels: int, nb_channels: int, num_blocks: int, cond_channels: int) -> None:
        super().__init__()
        C = nb_channels
        self.noise_emb = NoiseEmbedding(cond_channels)
        self.conv_in = nn.Conv2d(image_channels, C, kernel_size=3, padding=1)

        # num_blocks residual blocks at each level
        self.down1 = nn.ModuleList([ResidualBlock(C, cond_channels) for _ in range(num_blocks)])  # 32x32
        self.down2 = nn.ModuleList([ResidualBlock(C, cond_channels) for _ in range(num_blocks)])  # 16x16
        self.mid   = nn.ModuleList([ResidualBlock(C, cond_channels) for _ in range(num_blocks)])  # 8x8
        self.up2   = nn.ModuleList([ResidualBlock(C, cond_channels) for _ in range(num_blocks)])  # 16x16
        self.up1   = nn.ModuleList([ResidualBlock(C, cond_channels) for _ in range(num_blocks)])  # 32x32

        # after concatenation we have 2*C channels: a 1x1 conv brings it back to C
        self.merge2 = nn.Conv2d(2 * C, C, kernel_size=1)
        self.merge1 = nn.Conv2d(2 * C, C, kernel_size=1)

        self.conv_out = nn.Conv2d(C, image_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)   # zero init, as in model_conditional
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise)                    # (B, cond_channels)
        x = self.conv_in(noisy_input)                     # (B, C, 32, 32)

        # ---- going down ----
        for block in self.down1: x = block(x, cond)
        skip1 = x                                         # (B, C, 32, 32) kept for later
        x = F.avg_pool2d(x, 2)                            # (B, C, 16, 16)
        for block in self.down2: x = block(x, cond)
        skip2 = x                                         # (B, C, 16, 16) kept for later
        x = F.avg_pool2d(x, 2)                            # (B, C, 8, 8)

        # ---- bottom ----
        for block in self.mid: x = block(x, cond)         # (B, C, 8, 8)

        # ---- going up ----
        x = F.interpolate(x, scale_factor=2)              # (B, C, 16, 16)
        x = self.merge2(torch.cat([x, skip2], dim=1))     # (B, 2C, 16, 16) -> (B, C, 16, 16)
        for block in self.up2: x = block(x, cond)
        x = F.interpolate(x, scale_factor=2)              # (B, C, 32, 32)
        x = self.merge1(torch.cat([x, skip1], dim=1))     # (B, 2C, 32, 32) -> (B, C, 32, 32)
        for block in self.up1: x = block(x, cond)

        return self.conv_out(x)                           # (B, 1, 32, 32)
