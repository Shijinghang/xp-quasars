import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import optuna
from optuna.trial import TrialState
import joblib
from tqdm import tqdm
import copy

from dataloader import GAIADataset
from models import SpecNet, CatNet, FusionNet
from utils import calculate_classification_metrics, calculate_regression_metrics, get_scheduler

def get_args():
    parser = argparse.ArgumentParser(description="Train Gaia Classification/Regression Models")
    parser.add_argument("--mode", type=str, required=True, choices=['specnet', 'catnet', 'fusionnet', 'specnet-z'],
                        help="Model to train")
    parser.add_argument("--data_dir", type=str, default="./dataset/specnet_z", help="Directory containing data files")
    parser.add_argument("--lmdb_path", type=str, default="./dataset/sample.lmdb", help="Path to LMDB file")
    parser.add_argument("--preprocessor_path", type=str, default="./weights/preprocessor_pipeline.pkl", help="Path to preprocessor pickle")
    
    # Pretrained models for FusionNet
    parser.add_argument("--pretrained_spec", type=str, default="", help="Path to pretrained SpecNet checkpoint")
    parser.add_argument("--pretrained_cat", type=str, default="", help="Path to pretrained CatNet checkpoint")
    
    # Training control
    parser.add_argument("--optuna", action="store_true", help="Run Optuna hyperparameter search")
    parser.add_argument("--n_trials", type=int, default=100, help="Number of Optuna trials")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs (if not using Optuna or as upper limit)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (default, overridden by Optuna)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default, overridden by Optuna)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    
    return parser.parse_args()

def load_data(data_dir):
    """
    Load IDs and Labels. 
    Assumes standard naming convention in data_dir:
    - train_ids.npz, train_labels.npz
    - val_ids.npz, val_labels.npz
    """
    # Adjust suffix based on mode if necessary, or assume unified dataset
    # For SpecNet-Z, labels should be redshifts. For others, class indices.
    train_ids = np.load(os.path.join(data_dir, "train.npz"), allow_pickle=True)['ids']
    train_labels = np.load(os.path.join(data_dir, "train.npz"), allow_pickle=True)['labels']
    val_ids = np.load(os.path.join(data_dir, "val.npz"), allow_pickle=True)['ids']
    val_labels = np.load(os.path.join(data_dir, "val.npz"), allow_pickle=True)['labels']
        
    return train_ids, train_labels, val_ids, val_labels

def create_model(mode, trial=None, device="cpu", pretrained_spec="", pretrained_cat=""):
    dropout = 0.3
    if trial:
        dropout = trial.suggest_float("dropout", 0.0, 0.3)
    
    if mode == "specnet":
        model_cfg = {
            'coeff_input_dim': 110,
            'coeff_hidden_dims': [128, 128, 256, 256],
            'flux_input_channels': 1,
            'flux_channels': [16, 32, 64, 128],
            'fusion_hidden': 256,
            'head_layers': [128],
            'output_dim': 3,
            'dropout': dropout,
            'get_feature': False # Training for classification directly
        }
        model = SpecNet(**model_cfg)
        
    elif mode == "catnet":
        model_cfg = {
            'num_continuous': 11,
            'categories': [2, 2], # wise_mask, pm_mask
            'd_model': 128,
            'n_heads': 4,
            'num_layers': 4,
            'output_dim': 3,
            'dropout': dropout, # Use searched dropout
            'head_layers': [128],
            'get_feature': False
        }
        model = CatNet(**model_cfg)
        
    elif mode == "fusionnet":
        # FusionNet hardcodes sub-models internally in set_specnet/set_catnet
        # But we pass dropout for the head
        model = FusionNet(
            fusion_hidden=256,
            head_layers=[128],
            dropout=dropout,
            output_dim=3,
            meter_pretrain=pretrained_cat,
            spectra_pretrain=pretrained_spec
        )
        
    elif mode == "specnet-z":
        model_cfg = {
            'coeff_input_dim': 110,
            'coeff_hidden_dims': [128, 128, 256, 256],
            'flux_input_channels': 1,
            'flux_channels': [16, 32, 64, 128],
            'fusion_hidden': 256,
            'head_layers': [128],
            'output_dim': 1, # Regression
            'dropout': dropout,
            'get_feature': False
        }
        model = SpecNet(**model_cfg)
    
    return model.to(device)

def train_one_epoch(model, loader, optimizer, criterion, device, mode, scheduler=None):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    for data, label in loader:
        # Move data to device
        for k, v in data.items():
            data[k] = v.to(device)
        
        # Handle label type
        if mode == "specnet-z":
            label = label.float().to(device).unsqueeze(1) # [batch, 1]
        else:
            label = label.long().to(device)
            
        optimizer.zero_grad()
        output = model(data)
        
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
            
        running_loss += loss.item() * label.size(0)
        
        if mode == "specnet-z":
            all_preds.extend(output.detach().cpu().numpy().flatten())
            all_targets.extend(label.detach().cpu().numpy().flatten())
        else:
            preds = torch.argmax(output, dim=1)
            all_preds.extend(preds.detach().cpu().numpy())
            all_targets.extend(label.detach().cpu().numpy())
            
    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss, all_preds, all_targets

def validate(model, loader, criterion, device, mode):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, label in loader:
            for k, v in data.items():
                data[k] = v.to(device)
            
            if mode == "specnet-z":
                label = label.float().to(device).unsqueeze(1)
            else:
                label = label.long().to(device)
                
            output = model(data)
            loss = criterion(output, label)
            
            running_loss += loss.item() * label.size(0)
            
            if mode == "specnet-z":
                all_preds.extend(output.cpu().numpy().flatten())
                all_targets.extend(label.cpu().numpy().flatten())
            else:
                preds = torch.argmax(output, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(label.cpu().numpy())
                
    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss, all_preds, all_targets

def objective(trial, args, train_ids, train_labels, val_ids, val_labels):
    # Hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True)
    # batch_size search is moved down to depend on mode
    optimizer_name = trial.suggest_categorical("optimizer", ["SGD", "Adam", "AdamW"])
    
    # Scheduler params
    div_factor = trial.suggest_float("div_factor", 10, 100, log=True)
    final_div_factor = trial.suggest_float("final_div_factor", 100, 10000, log=True)
    pct_start = trial.suggest_float("pct_start", 0.1, 0.3, step=0.05)
    
    # Create Datasets & Loaders
    train_dataset = GAIADataset(train_ids, train_labels, args.lmdb_path, args.preprocessor_path, args.mode)
    val_dataset = GAIADataset(val_ids, val_labels, args.lmdb_path, args.preprocessor_path, args.mode)
    
    if args.mode == "specnet-z":
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 256, 512])
    else:
        batch_size = trial.suggest_categorical("batch_size", [512, 1024, 2048, 4096])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Model
    model = create_model(args.mode, trial, args.device, args.pretrained_spec, args.pretrained_cat)
    
    # Optimizer
    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        
    # Criterion
    if args.mode == "specnet-z":
        criterion = nn.MSELoss()
    else:
        criterion = nn.CrossEntropyLoss()
        
    # Scheduler
    scheduler = get_scheduler(optimizer, lr, len(train_loader), args.epochs, 
                              div_factor, final_div_factor, pct_start)
    
    # Training Loop with Early Stopping
    patience = int(args.epochs * 0.15)
    best_loss = float('inf')
    counter = 0
    
    for epoch in range(args.epochs):
        train_loss, _, _ = train_one_epoch(model, train_loader, optimizer, criterion, args.device, args.mode, scheduler)
        val_loss, preds, targets = validate(model, val_loader, criterion, args.device, args.mode)
        
        # Report to Optuna
        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
        # Early Stopping
        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
                
    return best_loss

def run_training(args):
    # Load Data
    print("Loading data...")
    train_ids, train_labels, val_ids, val_labels = load_data(args.data_dir)
    
    if args.optuna:
        print("Starting Optuna Study...")
        study = optuna.create_study(direction="minimize", pruner=optuna.pruners.MedianPruner())
        func = lambda trial: objective(trial, args, train_ids, train_labels, val_ids, val_labels)
        study.optimize(func, n_trials=args.n_trials)
        
        print("Best params:", study.best_params)
        print("Best value:", study.best_value)
        
        # Retrain with best params? Or just save the params.
        # Typically we want to return the best model. 
        # Here we just output the best params for manual run or implementing a retrain logic.
        
        # Let's save the best params
        os.makedirs(args.output_dir, exist_ok=True)
        joblib.dump(study.best_params, os.path.join(args.output_dir, f"best_params_{args.mode}.pkl"))
        
    else:
        # Standard Training Run (using args or defaults)
        print(f"Starting Standard Training for {args.mode}...")
        
        train_dataset = GAIADataset(train_ids, train_labels, args.lmdb_path, args.preprocessor_path, args.mode)
        val_dataset = GAIADataset(val_ids, val_labels, args.lmdb_path, args.preprocessor_path, args.mode)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
        model = create_model(args.mode, None, args.device, args.pretrained_spec, args.pretrained_cat)
        
        if args.mode == "specnet-z":
            criterion = nn.MSELoss()
        else:
            criterion = nn.CrossEntropyLoss()
            
        optimizer = optim.AdamW(model.parameters(), lr=args.lr) # Default optimizer
        
        # Use OneCycleLR with defaults if not specified
        scheduler = get_scheduler(optimizer, args.lr, len(train_loader), args.epochs)
        
        best_loss = float('inf')
        os.makedirs(args.output_dir, exist_ok=True)
        
        for epoch in range(args.epochs):
            train_loss, t_preds, t_targets = train_one_epoch(model, train_loader, optimizer, criterion, args.device, args.mode, scheduler)
            val_loss, v_preds, v_targets = validate(model, val_loader, criterion, args.device, args.mode)
            
            print(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
            
            # Metrics
            if args.mode == "specnet-z":
                metrics = calculate_regression_metrics(v_preds, v_targets)
                print(f"Val RMSE: {metrics['rmse']:.4f}, NMAD: {metrics['sigma_nmad']:.4f}, Outlier: {metrics['outlier_fraction']:.2f}%")
            else:
                metrics = calculate_classification_metrics(v_preds, v_targets)
                print(f"Val Acc: {metrics['accuracy']:.4f}, MCC: {metrics['mcc']:.4f}, F1(QSO): {metrics['f1_quasar']:.4f}")
            
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({'model': model.state_dict(), 'args': args}, 
                           os.path.join(args.output_dir, f"best_model_{args.mode}.pth"))
                print("Model saved.")

if __name__ == "__main__":
    args = get_args()
    run_training(args)
