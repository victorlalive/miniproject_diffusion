import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(
        self,
        image_channels: int,
        nb_channels: int,
        num_blocks: int,
        cond_channels: int,
    ) -> None:
        super().__init__()
        self.noise_emb = NoiseEmbedding(cond_channels)
        self.conv_in = nn.Conv2d(image_channels, nb_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([ResidualBlock(nb_channels, cond_channels) for _ in range(num_blocks)])  # CHANGED: blocks receive cond_channels
        self.conv_out = nn.Conv2d(nb_channels, image_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)  # NEW: zero init (advised in the instructions)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise)  # (B, cond_channels)
        x = self.conv_in(noisy_input)
        for block in self.blocks:
            x = block(x, cond)  # added here
        return self.conv_out(x)


class NoiseEmbedding(nn.Module):
    def __init__(self, cond_channels: int) -> None:
        super().__init__()
        assert cond_channels % 2 == 0
        self.register_buffer('weight', torch.randn(1, cond_channels // 2))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert input.ndim == 1
        f = 2 * torch.pi * input.unsqueeze(1) @ self.weight
        return torch.cat([f.cos(), f.sin()], dim=-1)


class CondBatchNorm2d(nn.Module):  # new class 
    def __init__(self, nb_channels: int, cond_channels: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(nb_channels, affine=False)       # BatchNorm without its own learnable parameters
        self.linear = nn.Linear(cond_channels, 2 * nb_channels)     # predicts gamma and beta from the noise embedding

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.linear(cond).chunk(2, dim=1)             # each (B, nb_channels)
        gamma = gamma.view(x.size(0), -1, 1, 1)                     # (B, nb_channels, 1, 1)
        beta = beta.view(x.size(0), -1, 1, 1)
        return self.norm(x) * (1 + gamma) + beta                    # 1 + gamma: behaves like a standard BatchNorm at init


class ResidualBlock(nn.Module):
    def __init__(self, nb_channels: int, cond_channels: int) -> None:  # CHANGED
        super().__init__()
        self.norm1 = CondBatchNorm2d(nb_channels, cond_channels)  # CHANGED
        self.conv1 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = CondBatchNorm2d(nb_channels, cond_channels)  # CHANGED
        self.conv2 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, stride=1, padding=1)
        nn.init.zeros_(self.conv2.weight)  # NEW: zero init (advised in the instructions)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:  # CHANGED
        y = self.conv1(F.relu(self.norm1(x, cond)))
        y = self.conv2(F.relu(self.norm2(y, cond)))
        return x + y