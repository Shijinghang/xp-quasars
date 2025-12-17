import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef

def calculate_classification_metrics(preds, labels):
    """
    Calculate classification metrics: Accuracy, Precision, Recall, F1, MCC.
    Assumes 3 classes: 0 (Star), 1 (Galaxy), 2 (Quasar).
    Uses 'weighted' average for multi-class metrics where applicable, 
    or returns per-class metrics if needed (simplified here to weighted/macro as summary).
    The paper uses one-vs-rest strategy for P/R/F1.
    """
    preds = np.array(preds)
    labels = np.array(labels)
    
    acc = accuracy_score(labels, preds)
    mcc = matthews_corrcoef(labels, preds)
    
    # Calculate per-class metrics to match paper's one-vs-rest style
    classes = [0, 1, 2] # Star, Galaxy, Quasar
    precision = precision_score(labels, preds, labels=classes, average=None, zero_division=0)
    recall = recall_score(labels, preds, labels=classes, average=None, zero_division=0)
    f1 = f1_score(labels, preds, labels=classes, average=None, zero_division=0)
    
    metrics = {
        "accuracy": acc,
        "mcc": mcc,
        "precision_star": precision[0],
        "recall_star": recall[0],
        "f1_star": f1[0],
        "precision_galaxy": precision[1],
        "recall_galaxy": recall[1],
        "f1_galaxy": f1[1],
        "precision_quasar": precision[2],
        "recall_quasar": recall[2],
        "f1_quasar": f1[2],
    }
    return metrics

def calculate_regression_metrics(preds, targets):
    """
    Calculate regression metrics: RMSE, sigma_NMAD, outlier fraction.
    """
    preds = np.array(preds)
    targets = np.array(targets)
    
    delta_z = targets - preds
    norm_diff = np.abs(delta_z) / (1 + targets)
    
    rmse = np.sqrt(np.mean(delta_z**2))
    
    median_delta_z = np.median(delta_z)
    abs_dev = np.abs(delta_z - median_delta_z) / (1 + targets)
    sigma_nmad = 1.4826 * np.median(abs_dev)
    
    outliers = np.abs(delta_z) / (1 + targets) > 0.15
    f_c = np.sum(outliers) / len(targets) * 100 # percentage
    
    metrics = {
        "rmse": rmse,
        "sigma_nmad": sigma_nmad,
        "outlier_fraction": f_c
    }
    return metrics

def get_scheduler(optimizer, max_lr, steps_per_epoch, max_epochs, div_factor=25, final_div_factor=10000, pct_start=0.3):
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        steps_per_epoch=steps_per_epoch,
        epochs=max_epochs,
        div_factor=div_factor,
        final_div_factor=final_div_factor,
        pct_start=pct_start
    )
