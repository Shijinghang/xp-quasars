# Unveiling Quasars in Gaia DR3: Multimodal Classification and Redshift Estimation

This repository contains the official PyTorch implementation of the paper **"Unveiling Quasars in Gaia DR3: Multimodal Classification and Redshift Estimation of XP Sources with Deep Learning"**.

We present a multimodal deep learning framework that classifies stars, galaxies, and quasars and accurately estimates quasar redshifts using *Gaia* DR3's low-resolution BP/RP (XP) spectra, alongside astrometric, photometric, and CatWISE mid-infrared data.

## 🌟 Key Features

*   **Multimodal Fusion**: Integrates 1D spectral series (XP spectra) with tabular data (astrometry & photometry).
*   **Hierarchical Architecture**:
    *   **SpecNet**: A dual-branch network (MLP + 1D-CNN) for processing XP coefficients and sampled flux.
    *   **CatNet**: A Transformer-based network for processing catalog features.
    *   **FusionNet**: A bilinear fusion network combining features from SpecNet and CatNet.
    *   **SpecNet-Z**: A regression model for precise quasar redshift estimation.
*   **High Performance**: Achieves 99.90% classification accuracy and robust redshift estimation ($\sigma_{\mathrm{NMAD}}=0.0048$).

## 📂 Project Structure

```
.
├── dataset/               # Data directory (see Data Access)
│   ├── catnet/            # Training ids and labels for CatNet
│   ├── specnet/           # Training ids and labels for SpecNet
│   ├── specnet_z/         # Training ids and labels for SpecNet-Z
│   └── sample.lmdb/       # Raw data storage (LMDB format)
├── weights/               # Pre-trained model weights
│   ├── CatNet.pth
│   ├── FusionNet.pth
│   ├── SpecNet.pth
│   ├── SpecNet-Z.pth
│   └── preprocessor_pipeline.pkl
├── dataloader.py          # PyTorch Dataset implementation
├── models.py              # Neural network architectures
├── train.py               # Training script
├── predict.py             # Inference/Prediction script
├── utils.py               # Utility functions (metrics, scheduling)
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## 🚀 Getting Started

### Prerequisites

*   Python 3.8+
*   PyTorch >= 1.12
*   NVIDIA GPU (Recommended for training)

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/Shijinghang/xp-quasars.git
    cd xp-quasars
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## 📊 Data Access

### Public Catalog
The final **XP-Quasars catalog** produced by this work is publicly available at:
[Zendo](10.5281/zenodo.17960118)

### Training Data
The training data consists of *Gaia* DR3 XP spectra and auxiliary catalogs (SDSS, DESI, CatWISE).
To reproduce the training:
1.  Download the raw data from the official *Gaia* archive and respective surveys.
2.  Process the raw tables into the required LMDB and Numpy formats.
3.  Ensure the `dataset/` directory is structured as shown in the Project Structure.

#### Data Format Details

**LMDB Storage (`dataset/sample.lmdb`)**:
The raw feature data is stored in an LMDB database for efficient random access.
*   **Key**: The *Gaia* `source_id` (string).
*   **Value**: A serialized (pickled) dictionary containing:
    ```python
    {
        "coeff": np.array,      # 110-dim XP coefficients
        "flux": np.array,       # 240-dim sampled flux
        "catalog": {            # Dictionary of catalog features
            "phot_g_mean_mag": float,
            "bp_rp": float,
            ...
        }
    }
    ```

**Dataset Split Directories**:
The subdirectories `dataset/catnet/`, `dataset/specnet/`, and `dataset/specnet_z/` do **not** contain the actual feature data. Instead, they store Numpy files (`.npz`) that define the train/validation/test splits.
*   Structure:
    ```
    dataset/specnet/
    ├── train.npz   # Contains 'ids' (source_ids) and 'labels'
    ├── val.npz     # Contains 'ids' (source_ids) and 'labels'
    └── test.npz    # Contains 'ids' (source_ids) and 'labels'
    ```
*   The `ids` array matches the keys in the LMDB database.
*   The `labels` array contains the ground truth (classification class or redshift).

## 💻 Usage

### Training
To train a model, use the `train.py` script. You can specify the model mode and other hyperparameters.

**Train SpecNet (Spectral Classification):**
```bash
python train.py --mode specnet --data_dir ./dataset/specnet --epochs 100 --batch_size 2048
```

**Train FusionNet (Multimodal Classification):**
```bash
python train.py --mode fusionnet --pretrained_spec ./weights/SpecNet.pth --pretrained_cat ./weights/CatNet.pth
```

**Train SpecNet-Z (Redshift Regression):**
```bash
python train.py --mode specnet-z --data_dir ./dataset/specnet_z --epochs 200
```

### Prediction / Inference
Use `predict.py` to run inference on single samples or integrate into your pipeline.

```python
from predict import GaiaPredictor

# Initialize
predictor = GaiaPredictor(
    mode='fusionnet',
    model_path='./weights/FusionNet.pth',
    preprocessor_path='./weights/preprocessor_pipeline.pkl'
)

# Input data (example)
data = {
    'flux': [...],   # 240-dim sampled flux
    'coeff': [...],  # 110-dim XP coefficients
    'catalog': {...} # Dictionary of catalog features
}

# Predict
result = predictor.predict(data)
print(result)
```

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

*   **Jing-Hang Shi**: [shijinghang24@mails.ucas.ac.cn](mailto:shijinghang24@mails.ucas.ac.cn)
*   **Yanxia Zhang**: [zyx@bao.ac.cn](mailto:zyx@bao.ac.cn)
*   **Ali Luo**: [lal@bao.ac.cn](mailto:lal@bao.ac.cn)
