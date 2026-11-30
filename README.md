# VisionGuard

Code and results for **"VisionGuard: Evaluating the Adversarial Robustness of Post-Training Quantised Vision Transformers and ConvNeXt Models"**.

VisionGuard measures how FP16 and INT8 post-training quantisation change the adversarial vulnerability of ViT-S/16 and ConvNeXt-T, fine-tuned on CIFAR-100 and Tiny-ImageNet. Attacks are FGSM and PGD under an ℓ∞ constraint. Success is always measured on the INT8 model as it runs in integer arithmetic.

## Repository contents

| Path | Description |
|---|---|
| `visionguard.py` | Experiment library: data, models, fine-tuning, INT8 quantisation, attacks, diagnostics, efficiency, analysis |
| `VisionGuard Experiments.ipynb` | Colab notebook that configures and runs the study |
| `requirements.txt` | Package versions used for the reported results |
| `results/fresh/analysis/` | Analysis tables on the fresh evaluation images (the reported results) |
| `results/fresh/seed_study/` | Calibration and attack seed study on the fresh images |
| `results/development/ln_float/` | Layer-normalisation control on the development images |

## Experimental protocol

* **Models and data.** ViT-S/16 and ConvNeXt-T (ImageNet pre-trained, fine-tuned for 15 epochs) on CIFAR-100 and Tiny-ImageNet. Evaluation uses class-stratified subsets of 1,000 test images.
* **Precisions.** FP32 (reference), FP16 and INT8 static post-training quantisation (PyTorch FX graph mode, oneDNN backend, 512 calibration images).
* **Threat models.** A0: FP32 white-box. A1: white-box through a fake-quantised proxy (QSim) that shares scales with the integer model, scored on the INT8 model; FP16 is attacked in FP16 with loss scaling. A2: transfer from the public FP32 model.
* **Matched evaluation set.** Attack success rates are computed only over images that FP32, FP16 and INT8 all classify correctly.
* **Statistics.** Bootstrap confidence intervals, McNemar tests with Holm correction, tipping points (the smallest budget at which attack success reaches 25 %, 50 % or 75 %).
* **Validation gates.** Gate 1 requires FP32 accuracy above 80 % on CIFAR-100. Gate 2 requires INT8 accuracy within 3 percentage points of FP32, at least 95 % top-1 agreement between QSim and the integer model, and integer kernels confirmed by the profiler.
* **Gradient-masking diagnostics.** D1–D5, a PGD K = 50 check, an FP16 gradient-underflow check and an APGD-CE check.
* **Development and fresh evaluation sets.** Configuration choices (operator policy, FP16 loss scale, proxy-agreement threshold) were made on a development subset (`eval_set="dev"`, seed 0). The reported results come from a disjoint fresh subset (`eval_set="fresh"`, seed 1), evaluated once with the same fine-tuned weights and calibrated quantisation state.

## Results layout

Tables in `results/fresh/analysis/` are produced by `vg.analyse` and the supplementary checks.

| File | Content |
|---|---|
| `asr.csv` | Attack success rate with bootstrap intervals and robust accuracy, per scenario and budget |
| `mcnemar.csv` | Paired tests against the FP32 white-box attack (raw and Holm-adjusted p-values) |
| `tipping.csv` | Tipping points and their shifts under quantisation |
| `gate1.csv`, `gate2.csv` | Validation gates and clean accuracy |
| `checks.csv` | Monotonicity and attack-ordering diagnostics (D1–D3) |
| `d4.csv`, `d5.csv`, `k50.csv` | Zero-gradient fractions, alternative-loss worst case, 50-step PGD check |
| `fp16_check.csv`, `apgd_check.csv` | FP16 gradient-underflow check and APGD-CE check |
| `eff.csv` | Model size and latency (measured once in the development session) |

## Implementation notes

* INT8 runs integer kernels on CPU through PyTorch FX graph mode with the oneDNN backend. Gradients for A1 come from a fake-quantised proxy that shares scales and zero-points with the integer model.
* Operators kept in float: resize and normalisation, attention products and softmax, residual additions, class-token concatenation, layer-scale multiplications and depthwise convolutions. In ConvNeXt-T the 18 in-block layer normalisations run as integer kernels in the default policy; `float_layernorm=True` keeps all of them in float (control experiment).
* FP16 white-box attacks use loss scaling (`FP16_LOSS_SCALE`), because unscaled half-precision input gradients underflow to zero for most pixels.
* Results, fine-tuned weights and calibrated quantisation scales are written to disk after every unit of work, and per-sample predictions for every attack are stored as `.npz`, so interrupted runs resume and every statistic can be recomputed without rerunning attacks.

## Reproduction workflow

The notebook is organised in numbered sections: environment (1), configuration (2), main experiment on the development set (3), efficiency measurement (4), analysis (5), supplementary checks (6), further studies (7), evaluation on fresh images (8) and archiving (9). Setting `MODE = "quick"` in Section 2 gives a dry run with one epoch and a few images.

## Limitations

Each model–dataset pair was fine-tuned once, the seed study varies only calibration images and the PGD random start, and the layer-normalisation control was run on the development images. See the paper for the full discussion.

## Citation

The reference will be added once the paper has a public identifier.
