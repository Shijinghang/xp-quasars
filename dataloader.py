import pickle
import math
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import lmdb

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


class GAIADataset(Dataset):

    def __init__(self, ids, labels, lmdb_path, preprocessor_path, model):
        self.ids = ids
        self.labels = labels
        self.preprocessor = joblib.load(preprocessor_path)
        self.lmdb_path = lmdb_path
        self.env = None
        self.model = model

    def _get_lmdb_env(self):
        if self.env is None:
            self.env = lmdb.open(self.lmdb_path,
                                 readonly=True,
                                 lock=False,
                                 readahead=False,
                                 meminit=False,
                                 max_readers=2048,
                                 map_size=5000000 * 1024 * 10 * 2)
        return self.env

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sample_id = self.ids[idx]
        label = self.labels[idx]

        env = self._get_lmdb_env()
        with env.begin() as txn:
            key_bytes = str(sample_id).encode('utf-8')
            value = txn.get(key_bytes)
            if value is None:
                raise ValueError(f"No data found for key {sample_id}")
            value = pickle.loads(value)

        data = {}
        if self.model in ['specnet', 'specnet-z', 'fusionnet']:
            flux = value['flux']
            coeff = value["coeff"]
            data['coeff'] = self._apply_l2_normalization(coeff).squeeze(0)  
            data['flux'] = self._apply_l2_normalization(flux)
        if self.model in ['catnet', 'fusionnet']:
            catalog = value["catalog"]
            data["catalog"] = self._process_catalog(catalog)
        label = torch.tensor(label, dtype=torch.float32)

        return data, label

    def _process_catalog(self, catalog):
        catalog_series = pd.Series(catalog)

        # Extract basic Gaia photometric features
        features = (catalog_series[["phot_g_mean_mag", "bp_rp", "bp_g", "g_rp", "pm", "parallax"]].values).tolist()

        # Add additional derived features
        uwe = math.sqrt(catalog_series["astrometric_chi2_al"] / (catalog_series["astrometric_n_good_obs_al"] - 5))
        relvarg = math.sqrt(catalog_series["phot_g_n_obs"] / catalog_series["phot_g_mean_flux_over_error"])
        phot_bp_rp_excess_factor = self.correct_flux_excess_factor(catalog_series["bp_rp"],
                                                                   catalog_series["phot_bp_rp_excess_factor"])

        # Add CatWISE infrared features
        w1 = catalog_series.get("w1mpro_pm")
        w2 = catalog_series.get("w2mpro_pm")
        G_w1 = catalog_series['phot_g_mean_mag'] - w1
        w1_w2 = w1 - w2
        features.extend([uwe, relvarg, phot_bp_rp_excess_factor, G_w1, w1_w2])
        features = self.preprocessor.transform([features])[0].tolist()

        # Handle missing CatWISE data with default values
        wise_mask = 1 if np.isnan(w1) else 0
        pm_mask = 1 if np.isnan(catalog_series['pm']) else 0
        features.extend([wise_mask, pm_mask])

        return torch.tensor(features, dtype=torch.float32)

    def _apply_l2_normalization(self, x):
        """
        Apply L2 normalization (Euclidean norm) to the data.

        Formula: X_normalized = X / ||X||_2
        Where:
        - ||X||_2 is the L2 norm of the vector X

        Args:
            data_array (np.ndarray): Input data array
            error_array (np.ndarray, optional): Error data array

        Returns:
            torch.Tensor: L2 normalized data tensor (shape [1, N]) or
            torch.Tensor: L2 normalized data and error tensor (shape [2, N])
        """
        # Calculate L2 norm
        l2_norm = np.linalg.norm(x)
        normalized_x = x / l2_norm
        return torch.tensor(normalized_x, dtype=torch.float32).reshape(1, -1)

    def correct_flux_excess_factor(self, bp_rp, phot_bp_rp_excess_factor):
        """
        Calculate the corrected flux excess factor for the input Gaia EDR3 data.
        
        Parameters
        ----------
        
        bp_rp: float, numpy.ndarray
            The (BP-RP) colour listed in the Gaia EDR3 archive.
        phot_bp_rp_excess_factor: float, numpy.ndarray
            The flux excess factor listed in the Gaia EDR3 archive.
            
        Returns
        -------
        
        The corrected value for the flux excess factor, which is zero for "normal" stars.
        
        Example
        -------
        
        phot_bp_rp_excess_factor_corr = correct_flux_excess_factor(bp_rp, phot_bp_rp_flux_excess_factor)
        """
        if np.isscalar(bp_rp) or np.isscalar(phot_bp_rp_excess_factor):
            bp_rp = np.float64(bp_rp)
            phot_bp_rp_excess_factor = np.float64(phot_bp_rp_excess_factor)

        if bp_rp.shape != phot_bp_rp_excess_factor.shape:
            raise ValueError('Function parameters must be of the same shape!')

        do_not_correct = np.isnan(bp_rp)
        bluerange = np.logical_not(do_not_correct) & (bp_rp < 0.5)
        greenrange = np.logical_not(do_not_correct) & (bp_rp >= 0.5) & (bp_rp < 4.0)
        redrange = np.logical_not(do_not_correct) & (bp_rp >= 4.0)

        correction = np.zeros_like(bp_rp)
        correction[bluerange] = 1.154360 + 0.033772 * bp_rp[bluerange] + 0.032277 * np.power(bp_rp[bluerange], 2)
        correction[greenrange] = 1.162004 + 0.011464*bp_rp[greenrange] + 0.049255*np.power(bp_rp[greenrange], 2) \
            - 0.005879*np.power(bp_rp[greenrange], 3)
        correction[redrange] = 1.057572 + 0.140537 * bp_rp[redrange]
        return phot_bp_rp_excess_factor - correction

    def close(self):
        """关闭LMDB环境"""
        if hasattr(self, 'env') and self.env is not None:
            self.env.close()
            self.env = None

    def __del__(self):
        """析构函数，确保LMDB环境被正确关闭"""
        self.close()
