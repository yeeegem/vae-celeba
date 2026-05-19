import torch
import torch.nn as nn


class ConvEncoder(nn.Module):
    """Maps a 64x64 RGB image to two LATENT_DIM vectors (mu, log_var)."""

    def __init__(self, latent_dim=128, base_ch=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, base_ch, 4, stride=2, padding=1),         # 32x32
            nn.SiLU(),
            nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1),     # 16x16
            nn.SiLU(),
            nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1), # 8x8
            nn.SiLU(),
            nn.Conv2d(base_ch * 4, base_ch * 8, 4, stride=2, padding=1), # 4x4
            nn.SiLU(),
        )
        self.flatten_dim = base_ch * 8 * 4 * 4   # 256 * 16 = 4096
        self.mu_head = nn.Linear(self.flatten_dim, latent_dim)
        self.log_var_head = nn.Linear(self.flatten_dim, latent_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.mu_head(h), self.log_var_head(h)


class ConvDecoder(nn.Module):
    """Maps a LATENT_DIM vector back to 64x64 RGB logits."""

    def __init__(self, latent_dim=128, base_ch=32):
        super().__init__()
        self.base_ch = base_ch
        self.proj = nn.Linear(latent_dim, base_ch * 8 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(base_ch * 2, base_ch, 4, stride=2, padding=1),      # 32x32
            nn.SiLU(),
            nn.ConvTranspose2d(base_ch, 3, 4, stride=2, padding=1),                # 64x64
        )

    def forward(self, z):
        h = self.proj(z).view(z.shape[0], self.base_ch * 8, 4, 4)
        return self.deconv(h)   # raw logits, sigmoid applied at the loss step
