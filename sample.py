import argparse
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch

from data import CelebADataset
from model import ConvEncoder, ConvDecoder
from vae import sample_prior, interpolate

LATENT_DIM = 128
N_SAMPLES = 64


def to_img(x):
    """Convert a (3, 64, 64) tensor in [0, 1] to a numpy HxWx3 array."""
    return x.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def save_grid(imgs, path, nrow=8):
    n = imgs.shape[0]
    ncol = math.ceil(n / nrow)
    fig, axes = plt.subplots(ncol, nrow, figsize=(nrow * 1.5, ncol * 1.5))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(to_img(imgs[i]))
        ax.axis("off")
    plt.tight_layout(pad=0.2)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def save_reconstruction(real, recon, path):
    """Two rows: real on top, reconstruction below."""
    n = real.shape[0]
    fig, axes = plt.subplots(2, n, figsize=(n * 1.5, 3.5))
    for col in range(n):
        axes[0, col].imshow(to_img(real[col]))
        axes[0, col].axis("off")
        axes[1, col].imshow(to_img(recon[col]))
        axes[1, col].axis("off")
    fig.text(0.005, 0.75, "real", va="center", rotation="vertical", fontsize=9)
    fig.text(0.005, 0.25, "reconstruction", va="center", rotation="vertical", fontsize=9)
    plt.tight_layout(rect=[0.03, 0, 1, 1], pad=0.2)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def save_interpolation(rows, path):
    """rows: list of (n_steps, 3, 64, 64) tensors."""
    nrow = len(rows)
    nstep = rows[0].shape[0]
    fig, axes = plt.subplots(nrow, nstep, figsize=(nstep * 1.2, nrow * 1.2))
    if nrow == 1:
        axes = axes[None]
    for r, row in enumerate(rows):
        for c in range(nstep):
            axes[r, c].imshow(to_img(row[c]))
            axes[r, c].axis("off")
    plt.tight_layout(pad=0.2)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def save_comparison(real, generated, path, nrow=8):
    """Real faces (top row) vs generated faces from the prior (bottom row)."""
    fig, axes = plt.subplots(2, nrow, figsize=(nrow * 1.5, 3.5))
    for col in range(nrow):
        axes[0, col].imshow(to_img(real[col]))
        axes[0, col].axis("off")
        axes[1, col].imshow(to_img(generated[col]))
        axes[1, col].axis("off")
    fig.text(0.005, 0.75, "real", va="center", rotation="vertical", fontsize=9)
    fig.text(0.005, 0.25, "generated", va="center", rotation="vertical", fontsize=9)
    plt.tight_layout(rect=[0.03, 0, 1, 1], pad=0.2)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


def save_interpolation_gif(decoder, zs, path, steps_per_pair=20, interval=60):
    """Walk through a sequence of latent codes zs in a loop, save as GIF.

    zs: (N, latent_dim) tensor. We interpolate pair-by-pair and loop back.
    Each frame shows a single 64x64 face.
    """
    frames = []
    n = zs.shape[0]
    with torch.no_grad():
        for i in range(n):
            z1 = zs[i]
            z2 = zs[(i + 1) % n]
            strip = interpolate(decoder, z1, z2, n_steps=steps_per_pair)
            frames.extend(strip)

    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.axis("off")
    imgs = []
    for f in frames:
        im = ax.imshow(to_img(f), animated=True)
        imgs.append([im])
    ani = animation.ArtistAnimation(fig, imgs, interval=interval, blit=True)
    ani.save(path, writer="pillow")
    plt.close(fig)
    print(f"saved {path}")


def epoch_from_checkpoint(path):
    name = os.path.splitext(os.path.basename(path))[0]
    for part in name.split("_"):
        if part.startswith("epoch") and part[5:].isdigit():
            return int(part[5:])
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", default="assets")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    epoch = epoch_from_checkpoint(args.checkpoint)
    prefix = f"epoch{epoch:04d}_"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = ConvEncoder(latent_dim=LATENT_DIM).to(device)
    decoder = ConvDecoder(latent_dim=LATENT_DIM).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder.eval()
    decoder.eval()

    # Grab real faces for comparison, reconstruction, and interpolation
    dataset = CelebADataset(image_size=64, split="train")
    indices = torch.randperm(len(dataset))[:16].tolist()
    real = torch.stack([dataset[i] for i in indices]).to(device)

    # 1. Real vs generated comparison
    samples = sample_prior(decoder, N_SAMPLES, device, latent_dim=LATENT_DIM)
    save_comparison(real[:8], samples[:8], os.path.join(args.out_dir, f"{prefix}comparison.png"))
    save_grid(samples, os.path.join(args.out_dir, f"{prefix}samples.png"))

    # 2. Reconstructions
    with torch.no_grad():
        mu, _ = encoder(real[:8])
        recon = torch.sigmoid(decoder(mu))
    save_reconstruction(real[:8], recon, os.path.join(args.out_dir, f"{prefix}reconstruction.png"))

    # 3. Latent-space interpolation between 4 pairs (static PNG)
    with torch.no_grad():
        mu_all, _ = encoder(real)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    rows = []
    for a, b in pairs:
        row = interpolate(decoder, mu_all[a], mu_all[b], n_steps=10)
        rows.append(row)
    save_interpolation(rows, os.path.join(args.out_dir, f"{prefix}interpolation.png"))

    # 4. Interpolation GIF: cycle through 6 real faces in latent space
    save_interpolation_gif(
        decoder,
        mu_all[:6],
        os.path.join(args.out_dir, f"{prefix}interpolation.gif"),
        steps_per_pair=25,
        interval=50,
    )


if __name__ == "__main__":
    main()
