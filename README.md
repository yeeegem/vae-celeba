# VAE on CelebA

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-CelebA-blue)
![Model](https://img.shields.io/badge/Model-VAE-purple)

A from-scratch implementation of a Variational Autoencoder trained on 64x64 CelebA faces.

![samples](assets/samples.png)

## How it works

A VAE is two networks joined by a probabilistic bottleneck. The **encoder** takes a face and outputs a Gaussian distribution over latent codes, parameterized by a mean and a log-variance. The **decoder** takes a sampled latent code and produces a face. Training optimizes a single objective called the ELBO, which has two pieces: a reconstruction term that rewards the decoder for recovering the input, and a KL-divergence term that pulls the encoder's distribution toward a fixed standard-normal prior.

The KL term is what makes a VAE generative rather than just an autoencoder. By forcing every input's encoded distribution to overlap with the standard normal, the latent space stays dense and continuous, so sampling a random latent from N(0, I) at test time decodes to a plausible new face. Without the KL pressure the encoder would scatter inputs into isolated points and the prior would land in empty regions of the decoder's input space.

Sampling is differentiable thanks to the reparameterization trick: instead of sampling z directly from the encoder's Gaussian, we sample a noise vector eps from a fixed standard normal and compute z as mu + sigma * eps. The randomness lives in eps, which does not depend on the encoder's weights, so gradients flow normally through mu and sigma.

The math behind all this is worked out step by step in the companion notebook `1.4_reparameterization_and_elbo.ipynb` in the parent directory.

## Setup

```bash
conda env create -f environment.yml
conda activate vae-celeba
```

CelebA images are downloaded automatically on first run via the HuggingFace `datasets` library and cached under `data/`. The full dataset is roughly 1.4 GB.

## Training

```bash
python train.py
```

To resume after interruption:

```bash
python train.py --resume checkpoints/ckpt_epoch0010.pt
```

Checkpoints are saved to `checkpoints/` every 5 epochs. Training for 50 epochs on an Nvidia RTX A5000 takes roughly 1.5 hours.

Hyperparameters used:

| Parameter | Value |
|---|---|
| Latent dimension | 128 |
| Image size | 64x64 RGB |
| Epochs | 50 |
| Batch size | 128 |
| Learning rate | 1e-4 (Adam) |
| Encoder base channels | 32, doubled per stride-2 conv |
| Decoder symmetric to encoder | |
| Parameter count | ~6M total (encoder + decoder) |

## Sampling

```bash
python sample.py --checkpoint checkpoints/ckpt_epoch0050.pt
```

This writes three figures to `assets/`:
- `samples.png`: 64 faces decoded from random latents drawn from the prior.
- `reconstruction.png`: 8 real faces alongside their encode-decode reconstructions.
- `interpolation.png`: 4 rows of 10 faces each, walking linearly in latent space between two real encoded faces.

Pass `--seed N` to vary the random selections.

## Results

Random samples (decoded from latents drawn from the prior):

![samples](assets/samples.png)

Reconstructions (real top, decoded bottom):

![reconstruction](assets/reconstruction.png)

Latent-space interpolation between pairs of real faces:

![interpolation](assets/interpolation.png)

Training loss curve (total ELBO plus the reconstruction vs KL breakdown):

![loss curve](assets/loss.png)

## A note on sample quality

VAE samples are characteristically softer than those of diffusion models or GANs. The Gaussian decoder under MSE loss is mean-seeking: when the encoder has any residual uncertainty about a face, the decoder hedges by averaging plausible reconstructions, which produces blur. Diffusion models avoid this by working at many noise levels and never directly minimizing pixel MSE. The tradeoff is intentional: VAEs give you a clean, continuous latent space for free, which is what makes interpolation work.

## Files

| File | What it does |
|---|---|
| `model.py` | Convolutional encoder and decoder |
| `vae.py` | Reparameterization, ELBO loss, sampling, interpolation |
| `data.py` | CelebA loader via HuggingFace `datasets` |
| `train.py` | Training loop with checkpointing and loss curve |
| `sample.py` | Generates the three demo figures |

## References

Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), ICLR 2014.

Doersch, [Tutorial on Variational Autoencoders](https://arxiv.org/abs/1606.05908), 2016.
