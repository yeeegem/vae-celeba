import torch
import torch.nn.functional as F


def reparameterize(mu, log_var):
    """z = mu + sigma * eps with eps ~ N(0, I). Sigma is exp(0.5 * log_var)."""
    sigma = torch.exp(0.5 * log_var)
    eps = torch.randn_like(sigma)
    return mu + sigma * eps


def vae_loss(x, x_logits, mu, log_var):
    """Negative ELBO for a Gaussian-decoder VAE with standard-normal prior.

    Returns (loss, recon, kl) summed over the batch.

    Reconstruction term: pixelwise MSE between sigmoid(logits) and x. We use
    sum reduction so the recon scale matches the KL scale per-image. The KL
    is the closed-form Gaussian-to-Gaussian formula from the 1.4 notebook.
    """
    x_recon = torch.sigmoid(x_logits)
    recon = F.mse_loss(x_recon, x, reduction="sum")
    # KL[N(mu, sigma^2 I) || N(0, I)] = 0.5 * sum(exp(log_var) + mu^2 - 1 - log_var)
    kl = 0.5 * torch.sum(log_var.exp() + mu.pow(2) - 1.0 - log_var)
    return recon + kl, recon, kl


@torch.no_grad()
def sample_prior(decoder, n, device, latent_dim=128):
    """Draw n latent codes from N(0, I) and decode them to images in [0, 1]."""
    z = torch.randn(n, latent_dim, device=device)
    return torch.sigmoid(decoder(z))


@torch.no_grad()
def interpolate(decoder, z1, z2, n_steps=10):
    """Linear walk from z1 to z2 in latent space, decoded.

    z1, z2: (latent_dim,) tensors on the same device as decoder.
    Returns: (n_steps, 3, 64, 64) tensor of images in [0, 1].
    """
    alphas = torch.linspace(0.0, 1.0, n_steps, device=z1.device).view(-1, 1)
    zs = (1.0 - alphas) * z1 + alphas * z2
    return torch.sigmoid(decoder(zs))
