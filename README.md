# SPADE Pix2Pix Image Generation

This project is Part 3 of a Generative AI coursework lab built in a Kaggle-style competition format. The objective was to generate realistic images from paired semantic/segmentation inputs using a conditional GAN pipeline.

## Overview

The source code implements a SPADE-style generator, multiscale PatchGAN discriminator, paired segmentation dataset loader, perceptual VGG loss, feature matching loss, FID/MiFID evaluation, checkpointing, and submission-image generation.

## What I Built

- Implemented SPADE normalization and SPADE ResNet generator blocks.
- Built a multiscale PatchGAN discriminator for conditional image generation.
- Added paired-image preprocessing that auto-detects segmentation and real-image halves.
- Combined adversarial, VGG perceptual, and feature-matching losses.
- Added FID and MiFID evaluation to support competition-style scoring.
- Included checkpoint save/load and submission generation utilities.

## Results

The original lab folder included a best-model checkpoint named `best_model_fid53.51.pt`, indicating a best recorded FID around `53.51`. The checkpoint itself is excluded from this repository because it is a large generated artifact.

## Project Structure

```text
.
├── part_3.py
├── README.md
├── requirements.txt
└── .gitignore
```

Expected local dataset layout:

```text
seg2photo_data/
├── train/
└── test/
```

Each paired image is expected to contain a segmentation map and target image side by side.

## How to Run

```bash
pip install -r requirements.txt
python part_3.py
```

Training is GPU-intensive and was designed for a lab/Kaggle-style accelerator environment.
