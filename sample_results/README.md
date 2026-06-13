# Sample Generation Results

This directory contains visual comparison samples demonstrating the differences between standard (baseline) EDM2 classifier-free guidance (CFG) and our modified extrapolation-based guidance. 

## Dataset and Dataset Omission Notice
The full ablation study generated **~50,000 images** on the ImageNet-64 benchmark to compute reliable quantitative metrics (FID and Recall). Due to storage limitations and open-source best practices, the complete set of generated images is **not** committed to this repository.

Instead, we provide:
1. **Representative Visual Samples**: A small set of sample generations in this folder to demonstrate immediate visual results.
2. **Replication Commands**: Command-line arguments in the root `README.md` to recreate the entire dataset and run the evaluation pipeline.

---

## Directory Structure

```text
sample_results/
├── README.md              # This file
├── baseline/              # Images generated using standard interpolation guidance
│   ├── seed0_original.png
│   └── seed2_original.png
└── modified/              # Images generated using extrapolation-based guidance
    ├── seed0_modified.png
    └── seed2_modified.png
```

---

## Qualitative Observations

### Standard Guidance (Baseline)
Standard guidance uses linear interpolation between the unconditional (guiding) network prediction $D_r$ and the conditional network prediction $D$:
$$D_{\text{baseline}} = (1 - w)D_r + w D = D_r + w(D - D_r)$$
*Observations:* Standard guidance produces highly coherent objects aligned with ImageNet classes, preserving realistic shapes and texture details.

### Extrapolation-based Guidance (Modified)
Our modified guidance uses extrapolation beyond the conditional model target:
$$D_{\text{modified}} = D + w(D - D_r) = D_r + (1 + w)(D - D_r) = D_r + v(D - D_r)$$
where $v = 1 + w$.
*Observations:* 
- Our modified guidance amplification achieves a significantly improved FID of **1.043** compared to the baseline **1.192**, demonstrating that guidance extrapolation enhances visual realism and sharpness.
- At high extrapolation scales (e.g., $w \ge 1.5$, effective $v \ge 2.5$), high-frequency noise artifacts, over-saturation, and structural distortion can occur, as analyzed in the project report.

---

## Generating Your Own Samples

To generate standard baseline samples:
```bash
python src/generate_images.py \
    --preset=edm2-img64-s-autog-fid \
    --outdir=sample_results/baseline \
    --seeds=0,2
```

To generate extrapolation-based guidance samples:
```bash
python src/generate_images_modified_keesha.py \
    --preset=edm2-img64-s-autog-fid \
    --outdir=sample_results/modified \
    --seeds=0,2
```
