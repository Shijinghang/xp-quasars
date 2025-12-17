import torch
import numpy as np
import pandas as pd
import joblib
import math
import os
import argparse
from models import SpecNet, CatNet, FusionNet
from train import create_model

class GaiaPredictor:
    def __init__(self, mode, model_path, preprocessor_path, device='cpu'):
        """
        Initialize the GaiaPredictor.

        Args:
            mode (str): One of ['specnet', 'catnet', 'fusionnet', 'specnet-z'].
            model_path (str): Path to the trained model checkpoint (.pth).
            preprocessor_path (str): Path to the preprocessor pipeline (.pkl).
            device (str): 'cpu' or 'cuda'.
        """
        self.mode = mode
        self.device = device
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")
        if not os.path.exists(preprocessor_path):
            raise FileNotFoundError(f"Preprocessor path not found: {preprocessor_path}")

        print(f"Loading preprocessor from {preprocessor_path}...")
        self.preprocessor = joblib.load(preprocessor_path)
        
        print(f"Creating model for mode: {mode}...")
        # Create model architecture
        self.model = create_model(mode, device=device)
        
        print(f"Loading weights from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
        
        # Handle key mismatch for FusionNet (legacy checkpoints)
        new_state_dict = {}
        for k, v in state_dict.items():
            new_k = k
            if k.startswith('meter_encoder.'):
                new_k = k.replace('meter_encoder.', 'catnet.')
            elif k.startswith('spectra_encoder.'):
                new_k = k.replace('spectra_encoder.', 'specnet.')
            new_state_dict[new_k] = v
            
        self.model.load_state_dict(new_state_dict)
            
        self.model.eval()

    def _apply_l2_normalization(self, x):
        """Apply L2 normalization."""
        l2_norm = np.linalg.norm(x)
        if l2_norm == 0:
            normalized_x = x
        else:
            normalized_x = x / l2_norm
        return torch.tensor(normalized_x, dtype=torch.float32).reshape(1, -1)

    def correct_flux_excess_factor(self, bp_rp, phot_bp_rp_excess_factor):
        """Calculate the corrected flux excess factor."""
        if np.isscalar(bp_rp) or np.isscalar(phot_bp_rp_excess_factor):
            bp_rp = np.float64(bp_rp)
            phot_bp_rp_excess_factor = np.float64(phot_bp_rp_excess_factor)

        is_scalar = np.ndim(bp_rp) == 0
        if is_scalar:
            bp_rp = np.array([bp_rp])
            phot_bp_rp_excess_factor = np.array([phot_bp_rp_excess_factor])

        do_not_correct = np.isnan(bp_rp)
        bluerange = np.logical_not(do_not_correct) & (bp_rp < 0.5)
        greenrange = np.logical_not(do_not_correct) & (bp_rp >= 0.5) & (bp_rp < 4.0)
        redrange = np.logical_not(do_not_correct) & (bp_rp >= 4.0)

        correction = np.zeros_like(bp_rp)
        correction[bluerange] = 1.154360 + 0.033772 * bp_rp[bluerange] + 0.032277 * np.power(bp_rp[bluerange], 2)
        correction[greenrange] = 1.162004 + 0.011464*bp_rp[greenrange] + 0.049255*np.power(bp_rp[greenrange], 2) \
            - 0.005879*np.power(bp_rp[greenrange], 3)
        correction[redrange] = 1.057572 + 0.140537 * bp_rp[redrange]
        
        corrected = phot_bp_rp_excess_factor - correction
        
        if is_scalar:
            return corrected[0]
        return corrected

    def _process_catalog(self, catalog):
        """Process catalog dictionary into tensor features."""
        # catalog is expected to be a dict or pandas Series
        catalog_series = pd.Series(catalog)

        # Extract basic Gaia photometric features
        keys = ["phot_g_mean_mag", "bp_rp", "bp_g", "g_rp", "pm", "parallax"]
        features = [float(catalog_series[k]) for k in keys]

        # Derived features
        astrometric_chi2_al = float(catalog_series["astrometric_chi2_al"])
        astrometric_n_good_obs_al = float(catalog_series["astrometric_n_good_obs_al"])
        phot_g_n_obs = float(catalog_series["phot_g_n_obs"])
        phot_g_mean_flux_over_error = float(catalog_series["phot_g_mean_flux_over_error"])
        
        if astrometric_n_good_obs_al > 5:
            uwe = math.sqrt(astrometric_chi2_al / (astrometric_n_good_obs_al - 5))
        else:
            uwe = 0.0 

        if phot_g_mean_flux_over_error != 0:
            relvarg = math.sqrt(phot_g_n_obs / phot_g_mean_flux_over_error)
        else:
            relvarg = 0.0

        bp_rp = float(catalog_series["bp_rp"])
        phot_bp_rp_excess_factor = float(catalog_series["phot_bp_rp_excess_factor"])
        phot_bp_rp_excess_factor_corr = self.correct_flux_excess_factor(bp_rp, phot_bp_rp_excess_factor)

        # CatWISE features
        w1 = catalog_series.get("w1mpro_pm")
        w2 = catalog_series.get("w2mpro_pm")
        
        w1 = float(w1) if w1 is not None else np.nan
        w2 = float(w2) if w2 is not None else np.nan
        
        G_w1 = float(catalog_series['phot_g_mean_mag']) - w1
        w1_w2 = w1 - w2
        
        features.extend([uwe, relvarg, phot_bp_rp_excess_factor_corr, G_w1, w1_w2])
        
        # Transform using sklearn pipeline
        features_transformed = self.preprocessor.transform([features])[0].tolist()

        # Handle masks
        wise_mask = 1 if np.isnan(w1) else 0
        pm_mask = 1 if np.isnan(catalog_series['pm']) else 0
        features_transformed.extend([wise_mask, pm_mask])

        return torch.tensor(features_transformed, dtype=torch.float32)

    def predict(self, input_data):
        """
        Run prediction on a single data sample.

        Args:
            input_data (dict): Dictionary containing:
                - 'flux': list/array (required for specnet/fusionnet/specnet-z)
                - 'coeff': list/array (required for specnet/fusionnet/specnet-z)
                - 'catalog': dict (required for catnet/fusionnet)
        
        Returns:
            result: 
                - For classification: {'class': int, 'probabilities': list}
                - For regression (specnet-z): float value
        """
        model_input = {}
        
        with torch.no_grad():
            if self.mode in ['specnet', 'specnet-z', 'fusionnet']:
                if 'flux' not in input_data or 'coeff' not in input_data:
                    raise ValueError(f"Mode {self.mode} requires 'flux' and 'coeff' in input data")
                
                flux = np.array(input_data['flux'])
                coeff = np.array(input_data['coeff'])
                
                # Preprocess and add batch dimension
                # flux: [1, 1, N]
                model_input['flux'] = self._apply_l2_normalization(flux).to(self.device).unsqueeze(0) 
                # coeff: [1, N]
                model_input['coeff'] = self._apply_l2_normalization(coeff).squeeze(0).to(self.device).unsqueeze(0)

            if self.mode in ['catnet', 'fusionnet']:
                if 'catalog' not in input_data:
                    raise ValueError(f"Mode {self.mode} requires 'catalog' in input data")
                
                catalog_tensor = self._process_catalog(input_data['catalog'])
                model_input['catalog'] = catalog_tensor.to(self.device).unsqueeze(0) # [1, Features]

            output = self.model(model_input)
            
            if self.mode == 'specnet-z':
                return output.item()
            else:
                probs = torch.softmax(output, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
                return {
                    'class': pred_class,
                    'probabilities': probs.cpu().numpy().tolist()[0]
                }

if __name__ == '__main__':
    # Simple CLI for testing
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, choices=['specnet', 'catnet', 'fusionnet', 'specnet-z'])
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--preprocessor_path', type=str, default='./weights/preprocessor_pipeline.pkl')
    # For real testing we would need a data file input, but for now we just instantiate
    args = parser.parse_args()
    
    print("Initializing predictor...")
    try:
        predictor = GaiaPredictor(args.mode, args.model_path, args.preprocessor_path)
        print("Predictor initialized successfully.")
    except Exception as e:
        print(f"Error initializing predictor: {e}")
