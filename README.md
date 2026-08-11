# Progressive GCN-Mamba for Rehabilitation Exercise Assessment

Official repository accompanying our manuscript on **Progressive GCN-Mamba with factorized spatio-temporal attribution for skeleton-based rehabilitation exercise assessment**.

The proposed framework combines coarse causal spatio-temporal encoding, structure-aware refinement, and factorized spatio-temporal attribution for continuous rehabilitation quality assessment.

---

## Code Release Status

The manuscript is currently under peer review.

To support reproducibility during the review stage, this repository provides the main experimental settings, preprocessing details, and representative results.

**The complete source code will be publicly released in this repository upon acceptance of the manuscript.**

---

## Environment

```
absl-py==2.3.1
antlr4-python3-runtime==4.9.3
causal_conv1d
certifi==2026.1.4
charset-normalizer==3.4.4
contourpy==1.3.2
cycler==0.12.1
einops==0.8.1
filelock==3.20.0
fonttools==4.62.1
fsspec==2025.12.0
grpcio==1.76.0
hf-xet==1.2.0
huggingface-hub==0.36.0
idna==3.11
Jinja2==3.1.6
kiwisolver==1.5.0
mamba_ssm
Markdown==3.10
MarkupSafe==2.1.5
matplotlib==3.10.8
mpmath==1.3.0
networkx==3.4.2
ninja==1.13.0
numpy==1.26.4
nvidia-cublas-cu12==12.1.3.1
nvidia-cuda-cupti-cu12==12.1.105
nvidia-cuda-nvrtc-cu12==12.1.105
nvidia-cuda-runtime-cu12==12.1.105
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.0.2.54
nvidia-curand-cu12==10.3.2.106
nvidia-cusolver-cu12==11.4.5.107
nvidia-cusparse-cu12==12.1.0.106
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.9.86
nvidia-nvtx-cu12==12.1.105
omegaconf==2.3.0
packaging==25.0
pandas==2.3.3
pillow==12.0.0
protobuf==6.33.4
pyparsing==3.3.2
python-dateutil==2.9.0.post0
pytz==2026.2
PyYAML==6.0.3
regex==2026.1.15
requests==2.32.5
safetensors==0.7.0
scipy==1.15.3
six==1.17.0
sympy==1.13.1
tensorboard==2.20.0
tensorboard-data-server==0.7.2
tokenizers==0.22.2
torch==2.5.1+cu121
torchaudio==2.5.1+cu121
torchvision==0.20.1+cu121
tqdm==4.67.1
transformers==4.57.6
triton==3.1.0
typing_extensions==4.15.0
tzdata==2026.3
urllib3==2.6.3
Werkzeug==3.1.5
```

---

## Dataset

We conducted the experiments using the following publicly available datasets: UI-PRMD, KIMORE, and EHE.

1. UI-PRMD: [download link](https://opendatalab.com/OpenDataLab/UI-PRMD/download). The original download page is no longer reliably accessible.

2. KIMORE: [download link](https://github.com/fokhruli/STGCN-rehab). The original download page is no longer reliably accessible.

3. EHE: [download link](https://github.com/bruceyo/egcnplusplus/tree/main/EHE_dataset). The EHE dataset is publicly released through the EGCN++ repository.

A recommended directory structure is:

```text
data/
├── UIPRMD_reg_DS/
├── ...
├── UIPRMD_reg_STS/
├── KIMORE_reg_LA/
├── ...
├── KIMORE_reg_TR/
├── EHE_reg_BWL/
├── ...
└── EHE_reg_WH/
```

---

## Data Preprocessing

### Skeleton normalization

Skeleton features are min-max normalized using statistics computed from the **training set**. The same normalization statistics are subsequently applied to the validation and test sets.

Regression scores are normalized by the **maximum score of the corresponding exercise** during training and restored to the original score scale for evaluation.

### Sequence-length handling

The three datasets use the following temporal lengths:

| Dataset | Sequence length | Temporal processing |
|---|---:|---|
| UI-PRMD | 213 frames | Fourier-based temporal resampling |
| KIMORE | 100 frames | No additional temporal resampling |
| EHE | 61 frames | Fourier-based temporal resampling |

For **KIMORE**, the 100-frame repetitions defined by the adopted preprocessing protocol are retained without additional temporal resampling.

For **UI-PRMD** and **EHE**, the original sequence lengths differ across exercise categories. Each joint-coordinate trajectory is therefore resampled along the temporal dimension to the dataset-specific average sequence length using Fourier-based resampling. The resulting lengths are 213 frames for UI-PRMD and 61 frames for EHE.

The temporal resampling is implemented with `scipy.signal.resample`.

### Data augmentation

No data augmentation is applied during training.

### Parameter initialization

Unless otherwise specified, learnable parameters use the default initialization schemes of the corresponding PyTorch modules.

---

## Model Configuration

The main model settings used in this work are:

| Setting | Value |
|---|---:|
| Embedding dimension | 128 |
| Selective SSM state dimension | 16 |
| AE-GC output channels | 128 |
| Prediction/attribution MLP hidden dimension | 128 |
| Temperature parameter | 1.0 |
| Spatial attribution regularization weight | 0.001 |
| Temporal attribution regularization weight | 0.01 |

For group-aware temporal modeling:

- **UI-PRMD:** 11 anatomical groups
- **KIMORE:** 5 anatomical groups
- **EHE:** 5 anatomical groups

The complete joint-to-group definitions are reported in the manuscript.

Temporal-to-spatial refinement is enabled only in the **parallel Mamba branch of SSTRB**.

---

## Training Settings

The main training settings are:

| Setting | Value |
|---|---:|
| Optimizer | AdamW |
| Initial learning rate | `1e-3` |
| Weight decay | `1e-2` |
| Batch size | 64 |
| Training epochs | 1000 |
| Warmup epochs | 50 |
| Final learning rate | `1e-5` |
| Learning-rate schedule | Linear warmup + cosine annealing |
| Repeated-run seeds | 100-109 |

For each run, the checkpoint with the best validation performance is selected. The test set is kept completely held out from both hyperparameter tuning and model selection, serving only for final evaluation.

Hyperparameters are tuned independently for each dataset using only the corresponding validation set.

---

## Evaluation Protocols

Two evaluation protocols are used in this work.

### Conventional random split

For **UI-PRMD** and **KIMORE**, 64%, 16%, and 20% of the samples are assigned to the training, validation, and test sets, respectively.

The split is fixed across all compared methods and repeated runs. This protocol is retained primarily for direct comparison with previous studies rather than for evaluating generalization to unseen subjects.

### Cross-subject split

A fixed subject-independent protocol is additionally used for **UI-PRMD**, **KIMORE**, and **EHE**. For each dataset, the training, validation, and test subject sets are mutually exclusive.

The overall subject assignments are summarized below:

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| UI-PRMD | Remaining available subjects | Subject 4 | Subject 8 |
| KIMORE | 55 subjects | 8 subjects | 15 subjects |
| EHE | 16 subjects | 4 subjects | 5 subjects |

For UI-PRMD, the effective training-subject set may differ across exercises because several participants have no available repetitions for particular exercise categories.

For KIMORE and EHE, exercise-specific exclusions are likewise applied when a subject has no available samples for a particular exercise.

---

## Repeated-Run Evaluation

For final performance evaluation, each method is independently trained **ten times** using random seeds **100--109**.

For each exercise, results are reported as mean ± standard deviation over the ten runs.

For overall performance, each metric is first averaged across exercise categories within each run. The mean, standard deviation, and 95% confidence interval are then computed from the ten run-level averages.

---

## Results

Representative interpretability results reported in the manuscript are shown below.

### Expert-performed squatting sample

<p align="center">
  <img src="results/figure_1.png" width="95%">
</p>


### Success and Failure Examples

<p align="center">
  <img src="results/figure_2.png" width="95%">
</p>