# Semantic Image Synthesis with SPADE GAN

A conditional image generation experiment that converts semantic segmentation maps into realistic RGB images while preserving the spatial layout of the input. Developed as part of a graduate Generative AI coursework competition.

## Research question

How can a generative model preserve spatial structure while synthesizing realistic textures and appearance from a semantic map? Conventional normalization can wash out spatial conditioning. SPADE (Spatially-Adaptive Denormalization) addresses this by learning spatially varying scale and bias from the segmentation map.

## End-to-end pipeline

```mermaid
flowchart TD
    A[Paired segmentation and RGB images] --> B[Split, identify and preprocess pairs]
    B --> C[Semantic map]
    C --> D[SPADE ResNet generator]
    D --> E[Generated RGB image]
    B --> F[Real RGB target]
    C --> G[Multiscale conditional PatchGAN]
    E --> G
    F --> G
    E --> H[Perceptual and feature matching losses]
    F --> H
    G --> I[Adversarial hinge loss]
    H --> J[Generator optimization]
    I --> J
    J --> K[Periodic FID evaluation and checkpointing]
```

## Implementation

| Component | Approach |
|---|---|
| Dataset | Side-by-side segmentation and target images; automatic identification of image halves; paired preprocessing and training augmentation |
| Generator | SPADE normalization and residual blocks, conditioned on the input segmentation map |
| Discriminator | Conditional PatchGAN at multiple image scales; intermediate feature maps for feature matching |
| Objective | Adversarial hinge loss, VGG perceptual loss and discriminator feature matching |
| Evaluation | Inception-feature FID and a custom memorization-distance calculation labeled MiFID in the code |
| Experiment management | Progress logging, sample visualization, periodic evaluation, checkpoint saving/loading and submission export |

The generator learns to synthesize appearance conditioned on the map. The discriminator compares real and generated image pairs at different scales. The perceptual and feature-matching terms complement adversarial training by encouraging similarity in learned representations.

## Training and evaluation

The script uses PyTorch, with 256 × 256 as the default image size in the dataset and generator definitions. It contains separate generator and discriminator optimizers, learning-rate scheduling and configurable batch size and epoch count. FID is evaluated every five epochs; the best checkpoint is selected by FID, with additional checkpoints every twenty epochs.

**Recorded result:** an archived coursework checkpoint was named `best_model_fid53.51.pt`, indicating a recorded FID of approximately **53.51**. The checkpoint and full run logs are not included here, so this figure is not an independently reproduced benchmark. Lower FID generally indicates closer real/generated feature distributions under the same evaluation protocol.

## Relevance to imaging research

Spatially conditioned synthesis is a useful methodological foundation for studying image-to-image translation and structural preservation. This experiment uses nonclinical paired images; it does not establish medical image fidelity, diagnostic performance or applicability to MRI contrast synthesis. Clinical use would require appropriate paired data, modality-specific validation, independent test sets and assessment of anatomical and pathological consistency.

## Reproduce the experiment

```bash
git clone https://github.com/Gthejesraj/spade-semantic-image-synthesis.git
cd spade-semantic-image-synthesis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python part_3.py
```

Expected dataset structure:

```text
seg2photo_data/
  train/   # paired semantic map and RGB target images
  test/    # paired evaluation images
```

Inspect the dataset and checkpoint paths in [part_3.py](part_3.py) before running. A CUDA-capable GPU is recommended. The original dataset, generated images and model weights are not distributed in this repository. Exact historical results require the original data and run configuration.

## Repository contents

- [part_3.py](part_3.py): model definitions, preprocessing, training, evaluation and export.
- [requirements.txt](requirements.txt): dependencies.

## References

- Park et al., [Semantic Image Synthesis with Spatially-Adaptive Normalization](https://arxiv.org/abs/1903.07291), CVPR 2019.
- Wang et al., [High-Resolution Image Synthesis and Semantic Manipulation with Conditional GANs](https://arxiv.org/abs/1711.11585), CVPR 2018.
- Heusel et al., [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500), NeurIPS 2017.

**Author:** Thejes Raj Gangadhar — graduate coursework project.
