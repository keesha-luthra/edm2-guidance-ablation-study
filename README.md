# EDM2 Guidance Ablation Study on ImageNet-64

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

This repository contains the source code, reports, and ablation results for our research study on **EDM2 (Elucidating the Design Space of Diffusion-Based Generative Models - Version 2)**. This research was conducted under the supervision of **Prof. Shekhar Verma** at the **Indian Institute of Information Technology, Allahabad (IIIT Allahabad)**.

The primary objective of this work was to evaluate the trade-offs between image quality (fidelity) and sample diversity by modifying the Classifier-Free Guidance (CFG) schedule. Specifically, we reproduced the EDM2 baseline on the ImageNet-64 benchmark, generated approximately 50,000 images, and investigated alternative guidance strategies including **extrapolation-based guidance**, **alternating step guidance**, and **Langevin dynamics correction**.

---

## 📌 Repository Structure

```text
edm2-guidance-ablation-study/
├── README.md                           # Research project overview and guide
├── LICENSE                             # MIT License
├── .gitignore                          # Python & Deep Learning ignores
├── requirements.txt                    # Project dependencies
│
├── src/                                # Cleaned and documented source files
│   ├── generate_images.py              # Baseline EDM2 image generator (linear CFG)
│   ├── generate_images_modified_keesha.py # Extrapolation-based guidance generator
│   ├── generate_images_even_odd.py     # Alternating step guidance generator
│   ├── generate_images_Langevin.py     # Score-based Langevin correction generator
│   └── evaluator.py                    # TF-based evaluator (FID, sFID, Precision/Recall)
│
├── report/
│   └── Report_Final.pdf                # Academic research report PDF
│
├── presentation/
│   └── RM_Final.pptx                   # Research presentation slide deck
│
├── sample_results/                     # Representative output comparisons
│   ├── README.md                       # Documentation of sample outputs
│   ├── baseline/                       # Sample baseline EDM2 outputs
│   └── modified/                       # Sample modified guidance outputs
│
└── figures/                            # Figure assets for documentation
```

---

## 📖 Research Overview

### What is EDM2?
**EDM2** is a state-of-the-art diffusion framework proposed by Karras et al. (NVIDIA). It refines the design space of diffusion models by utilizing post-hoc reconstructions, stabilizing training networks, and adopting an adaptive "autoguide" setup. Autoguide dynamically balances conditional generation by scaling predictions relative to a smaller unconditional guidance network.

### ImageNet-64 Benchmark
Evaluating diffusion models on high-resolution ImageNet classes is computationally demanding. The **ImageNet-64** dataset (64x64 resolution downsampled from ImageNet) serves as the gold-standard benchmark in generative modeling literature, allowing for dense hyperparameter sweeps and reliable computation of quantitative metrics like Fréchet Inception Distance (FID) and Recall.

### Motivation for Guidance Ablation
Classifier-Free Guidance (CFG) controls the trade-off between realism (image fidelity) and variety (diversity). High guidance scales can lead to high-frequency noise artifacts, over-saturation, and a reduction in sample diversity. Our ablation study investigates:
1. **Extrapolation-based Guidance**: Amplifying conditional signals beyond standard convex boundaries to test boundaries of image fidelity.
2. **Alternating Guidance steps**: Skipping guidance steps to save compute without sacrificing visual fidelity.
3. **Langevin Dynamics Correction**: Injecting score-guided noise steps to stabilize generative samples at high guidance scales.

---

## 🚀 Key Contributions

- **EDM2 Replication**: Successfully reproduced and scaled the EDM2 framework on the ImageNet-64 benchmark.
- **Large-Scale Generation**: Generated **~50,000 images** to compute statistically sound qualitative and quantitative metrics.
- **Guidance Mechanism Modifications**:
  - Implemented an **extrapolation guidance** formula.
  - Implemented an **alternating step (even/odd)** guidance schedule.
  - Integrated a **Langevin correction** step to stabilize diffusion steps.
- **Quantitative Evaluation**: Calculated FID, sFID, Precision, and Recall comparing baseline models against modified schedules.
- **Comparative Analysis**: Showed that our modified guidance amplification/extrapolation achieves a significant quality boost, yielding an FID of **1.043** compared to the baseline **1.192**. For our alternating step (Even-Odd) guidance schedule, we demonstrated that halving the guidance operations maintains sample diversity, achieving a Recall of **0.6512** (compared to baseline **0.6500**) at scale 0.8.

---

## 🔬 Methodology & Formulations

In standard EDM2, classifier-free guidance is expressed as a linear interpolation between the unconditional model output $D_r$ (guiding network) and the conditional model output $D$ (main network):
$$D_{\text{baseline}} = (1 - w)D_r + w D = D_r + w(D - D_r) \quad \text{for } w \in [0, 1]$$

### 1. Extrapolation-based Guidance (`generate_images_modified_keesha.py`)
We modified the guidance formula to allow extrapolation beyond the boundaries of standard conditional targets:
$$D_{\text{modified}} = D + w(D - D_r) = D_r + (1 + w)(D - D_r) = D_r + v(D - D_r)$$
where $v = 1 + w$ represents the effective amplification factor. This scales the vector pointing from the guiding distribution $D_r$ towards the conditional target $D$, amplifying class-salient features.

### 2. Alternating Steps Schedule (`generate_images_even_odd.py`)
To accelerate generation time (as unconditional guiding network passes double the compute per step), guidance is only computed on even steps:
$$D_t = 
\begin{cases} 
D_r + w(D - D_r) & \text{if } t \text{ is even} \\
D & \text{if } t \text{ is odd} 
\end{cases}$$

### 3. Langevin Dynamics Correction (`generate_images_Langevin.py`)
To counteract structural distortion at high guidance strengths, we inject a Langevin step back towards the score direction in the late stages of reverse diffusion:
$$x_{t-\delta} = x_t + \epsilon_t \nabla_{x} \log p(x_t) + \sqrt{2\epsilon_t} z_t \quad \text{where } z_t \sim \mathcal{N}(0, I)$$
where the score function is approximated using the denoised estimate $\nabla_x \log p(x_t) \approx \frac{x_0 - x_t}{\sigma_t^2}$.

---

## 📊 Quantitative Results

We evaluate our models on the ImageNet-64 benchmark using standard Fréchet Inception Distance (FID) and Recall (diversity). Below are the compiled results of our ablation study:

### 1. CFG Scheduling and Alternating Steps (Even-Odd)
This experiment compares standard baseline EDM2 interpolation against our alternating step guidance schedule (Even-Odd CFG) at different guidance scales.

| Setting | Guidance Scale ($w$) | FID ↓ | Recall ↑ |
| :--- | :---: | :---: | :---: |
| **Baseline EDM2** | 2.2 | 1.192 | **0.6500** |
| **Even-Odd CFG** | 0.8 | 1.490 | **0.6512** |
| **Even-Odd CFG** | 1.2 | 1.790 | 0.6114 |

*Note: The Even-Odd CFG schedule halves the guidance computation load by only computing guidance on even steps, achieving comparable recall (0.6512 vs 0.6500) at $w=0.8$.*

### 2. Guidance Amplification/Extrapolation (FID Comparison)
This experiment evaluates standard EDM2 baseline guidance against our modified extrapolation-based guidance (Guidance Amplification).

| Method | Guidance Formula | FID ↓ |
| :--- | :--- | :---: |
| **Original EDM2 Baseline** | $D_r + w(D - D_r)$ | 1.192 |
| **Modified (Amplification)** | $D + w(D - D_r)$ | **1.043** |

*Note: Our modified guidance amplification formula achieves a significantly improved FID of **1.043** compared to the baseline **1.192**, demonstrating that extrapolating beyond the conditional target significantly enhances visual fidelity.*

---

## 🖼️ Visual Comparisons

Below is a representative side-by-side visual comparison between standard baseline EDM2 interpolation and our modified extrapolation guidance:

| Seed 0 (Baseline) | Seed 0 (Extrapolation Guidance) |
| :---: | :---: |
| ![Seed 0 Baseline](sample_results/baseline/seed0_original.png) | ![Seed 0 Modified](sample_results/modified/seed0_modified.png) |

| Seed 2 (Baseline) | Seed 2 (Extrapolation Guidance) |
| :---: | :---: |
| ![Seed 2 Baseline](sample_results/baseline/seed2_original.png) | ![Seed 2 Modified](sample_results/modified/seed2_modified.png) |

---

## 🛠️ Setup & Installation

### Prerequisites
Make sure PyTorch (CUDA-supported) and TensorFlow (needed for evaluation metrics) are configured.

### Dependencies
1. Clone the repository:
   ```bash
   git clone https://github.com/keesha-luthra/edm2-guidance-ablation-study.git
   cd edm2-guidance-ablation-study
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. **NVIDIA EDM2 Components**: To run these scripts, you must place the NVIDIA EDM2 codebase helper modules `dnnlib` and `torch_utils` in the project root directory or add them to your environment's `PYTHONPATH`. They can be obtained from the [Official EDM2 GitHub Repository](https://github.com/NVlabs/edm2).

---

## 💻 Running the Experiments

All python scripts are executable from the CLI. Model weights are automatically downloaded from the NVIDIA post-hoc reconstruction CDN on first run.

### 1. Generate Baseline Images
```bash
python src/generate_images.py --preset=edm2-img64-s-autog-fid --outdir=outputs/baseline --seeds=0-49999 --subdirs
```

### 2. Generate Extrapolation Images (Modified Guidance)
```bash
python src/generate_images_modified_keesha.py --preset=edm2-img64-s-autog-fid --outdir=outputs/extrapolation --seeds=0-49999 --subdirs
```

### 3. Generate Alternating Guidance steps
```bash
python src/generate_images_even_odd.py --preset=edm2-img64-s-autog-fid --outdir=outputs/even_odd --seeds=0-49999 --subdirs
```

### 4. Generate with Langevin dynamics correction
```bash
python src/generate_images_Langevin.py --preset=edm2-img64-s-autog-fid --outdir=outputs/langevin --eta=0.05 --seeds=0-49999 --subdirs
```

### 5. Running the Evaluator
To evaluate FID, sFID, Precision, and Recall, pack your generated image directory into an `.npz` file and evaluate it against the reference ImageNet-64 validation NPZ:
```bash
python src/evaluator.py path_to_reference_imagenet64.npz path_to_generated_samples.npz
```

---

## 📈 Future Work

- **Alternative Guidance Schedules**: Investigating cosine, sigmoid, or time-step dependent guidance strengths.
- **Larger-scale Evaluation**: Testing the extrapolation guidance formulation on higher resolution models (ImageNet-512).
- **Different Diffusion Architectures**: Testing guidance extrapolation on modern DiT (Diffusion Transformer) or flow-matching backbones.
- **Classifier-Free Guidance Analysis**: Exploring semantic compositionality and text-image alignment on text-to-image models (e.g., Stable Diffusion).

---

## 🤝 Citation

If you find this research or codebase helpful in your work, please cite it as follows:

```bibtex
@misc{luthra2026edm2guidance,
  author       = {Keesha Luthra and Shekhar Verma},
  title        = {EDM2 Guidance Ablation Study on ImageNet-64},
  howpublished = {GitHub Repository},
  year         = {2026},
  url          = {https://github.com/keesha-luthra/edm2-guidance-ablation-study}
}
```

---
*Developed as a research study under Prof. Shekhar Verma, Indian Institute of Information Technology, Allahabad.*
