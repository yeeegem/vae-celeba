# VAE on CelebA

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-CelebA-blue)
![Model](https://img.shields.io/badge/Model-VAE-purple)

A Variational Autoencoder trained on 64x64 CelebA faces. The point of the project is to build a continuous latent space and use it three ways: sample new faces from the prior, encode-decode real ones, and interpolate between two faces.

![interpolation](assets/interpolation.gif)

## Architecture

Encoder: four stride-2 convolutions (3 → 32 → 64 → 128 → 256 channels), flatten, two linear heads producing mu and log-variance.

Decoder: linear projection to 4x4x256, four stride-2 transposed convolutions back to 64x64x3. SiLU activations throughout. Sigmoid on the output, MSE + closed-form Gaussian KL as the loss.

| Parameter | Value |
|---|---|
| Latent dim | 128 |
| Image size | 64x64 RGB |
| Epochs | 100 |
| Batch size | 1024 |
| Learning rate | 1e-4 (Adam) |
| Total parameters | ~6M |

## Setup

```bash
conda env create -f environment.yml
conda activate vae-celeba
```

CelebA is downloaded automatically on first run via HuggingFace `datasets` and cached under `data/` (~1.4 GB).

## Training

```bash
python train.py
python train.py --resume checkpoints/ckpt_epoch0010.pt   # to resume
```

Checkpoints saved every 5 epochs. 100 epochs on an RTX A5000 takes ~15 minutes.

## Sampling

```bash
python sample.py --checkpoint checkpoints/ckpt_epoch0050.pt
```

Writes three figures to `assets/`: random samples, real-vs-reconstruction pairs, and latent-space interpolations.

## Results

![comparison](assets/comparison.png)

![loss curve](assets/loss.png)

## References

Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), ICLR 2014.

Doersch, [Tutorial on Variational Autoencoders](https://arxiv.org/abs/1606.05908), 2016.
