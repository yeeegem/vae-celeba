import argparse
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from data import CelebADataset
from model import ConvEncoder, ConvDecoder
from vae import vae_loss, reparameterize


LATENT_DIM = 128   # size of the latent code z
BATCH_SIZE = 1024   # images per gradient step
LR = 1e-4          # Adam learning rate
N_EPOCHS = 100      # total training epochs
SAVE_EVERY = 5     # checkpoint every N epochs
LOG_EVERY = 200    # print loss every N steps
CHECKPOINT_DIR = "checkpoints"
ASSETS_DIR = "assets"


def save_loss_plot(history, path):
    """Two-panel plot: total loss per epoch on top, recon vs KL breakdown below."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    epochs = range(1, len(history["total"]) + 1)
    axes[0].plot(epochs, history["total"], label="total")
    axes[0].set_ylabel("loss / image")
    axes[0].set_title("training loss")
    axes[0].legend()
    axes[1].plot(epochs, history["recon"], label="reconstruction (MSE)")
    axes[1].plot(epochs, history["kl"], label="KL")
    axes[1].set_ylabel("loss / image")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    dataset = CelebADataset(image_size=64, split="train")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True,
                        persistent_workers=True)
    print(f"dataset size: {len(dataset)}")

    encoder = ConvEncoder(latent_dim=LATENT_DIM).to(device)
    decoder = ConvDecoder(latent_dim=LATENT_DIM).to(device)
    n_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters())
    print(f"parameter count: {n_params/1e6:.2f}M")

    opt = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=LR)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    start_epoch = 1
    total_steps = 0
    history = {"total": [], "recon": [], "kl": []}

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        encoder.load_state_dict(ckpt["encoder"])
        decoder.load_state_dict(ckpt["decoder"])
        opt.load_state_dict(ckpt["optimizer"])
        history = ckpt.get("history", history)
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {args.resume}, starting at epoch {start_epoch}")

    for epoch in range(start_epoch, N_EPOCHS + 1):
        encoder.train()
        decoder.train()
        sum_total, sum_recon, sum_kl, n_seen = 0.0, 0.0, 0.0, 0
        t0 = time.time()

        for x in loader:
            x = x.to(device, non_blocking=True)

            mu, log_var = encoder(x)
            z = reparameterize(mu, log_var)
            x_logits = decoder(z)
            loss, recon, kl = vae_loss(x, x_logits, mu, log_var)

            opt.zero_grad()
            loss.backward()
            opt.step()

            sum_total += loss.item()
            sum_recon += recon.item()
            sum_kl += kl.item()
            n_seen += x.shape[0]
            total_steps += 1

            if total_steps % LOG_EVERY == 0:
                print(f"epoch {epoch:>3}  step {total_steps:>7}  "
                      f"loss/x {loss.item()/x.shape[0]:7.2f}  "
                      f"recon/x {recon.item()/x.shape[0]:7.2f}  "
                      f"kl/x {kl.item()/x.shape[0]:6.2f}")

        avg_total = sum_total / n_seen
        avg_recon = sum_recon / n_seen
        avg_kl = sum_kl / n_seen
        history["total"].append(avg_total)
        history["recon"].append(avg_recon)
        history["kl"].append(avg_kl)
        elapsed = time.time() - t0
        print(f"epoch {epoch:>3}  avg loss/x {avg_total:7.2f}  "
              f"recon/x {avg_recon:7.2f}  kl/x {avg_kl:6.2f}  "
              f"time {elapsed:.1f}s")

        if epoch % SAVE_EVERY == 0:
            path = os.path.join(CHECKPOINT_DIR, f"ckpt_epoch{epoch:04d}.pt")
            torch.save({
                "epoch": epoch,
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "optimizer": opt.state_dict(),
                "history": history,
            }, path)
            save_loss_plot(history, os.path.join(ASSETS_DIR, "loss.png"))
            print(f"saved {path}")


if __name__ == "__main__":
    main()
