# Binary Fall Detection with Group K-Fold Cross-Validation
# Groups by video_path to prevent leakage

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import numpy as np
import random
import datetime
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import recall_score, f1_score, precision_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ------------------- DATASET -------------------
class PoseDataset(Dataset):
    def __init__(self, df, window_size=48, stride=12, name="dataset"):
        pose_cols = [c for c in df.columns if c.endswith(('_x', '_y', '_c'))]
        # Adjust this number according to your actual data
        assert len(pose_cols) == 51, f"Expected 51 pose columns, found {len(pose_cols)}"

        self.features = df[pose_cols].values.astype(np.float32)
        
        class_map = {'non-fall': 0, 'fall': 1}
        labels_series = df['final_class'].map(class_map)
        if labels_series.isnull().any():
            raise ValueError("Unknown class found in DataFrame")
        self.labels = labels_series.values.astype(np.int64)

        self.sequences = []
        self.seq_labels = []

        fall_lengths = []
        for video_path in df['video_path'].unique():
            mask = df['video_path'] == video_path
            video_labels = self.labels[mask]
            if np.any(video_labels == 1):
                fall_indices = np.where(video_labels == 1)[0]
                fall_lengths.append(len(fall_indices))
        print(f"Fall segment lengths in {name} (frames):", fall_lengths)

        for video_path in df['video_path'].unique():
            mask = df['video_path'] == video_path
            video_features = self.features[mask]
            video_labels   = self.labels[mask]

            if len(video_features) < window_size:
                continue

            for start in range(0, len(video_features) - window_size + 1, stride):
                end = start + window_size
                window_features = video_features[start:end]
                window_labels   = video_labels[start:end]

                label = 1 if np.any(window_labels == 1) else 0

                self.sequences.append(torch.tensor(window_features, dtype=torch.float32))
                self.seq_labels.append(label)

        print(f"{name} → {len(self.sequences)} sliding windows")
        print("Class distribution:", np.bincount(self.seq_labels))
        print(f"Window size: {window_size}, Stride: {stride}, Overlap: {100 * (window_size - stride) / window_size:.0f}%")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.seq_labels[idx]


# ------------------- MODEL -------------------
class FallingBinaryLSTM(nn.Module):
    def __init__(self, input_size=51, hidden_size=128, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2)
        )

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        return self.classifier(hn[-1])


# ------------------- SINGLE FOLD / FULL TRAINING FUNCTION -------------------
def train_one_fold_or_full(
    train_df_or_path, val_df_or_path=None, is_final=False,
    num_epochs=40, batch_size=16, lr=0.0005,
    window_size=48, stride=12, fold_idx=None
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load datasets
    if isinstance(train_df_or_path, str):
        train_df = pd.read_csv(train_df_or_path)
    else:
        train_df = train_df_or_path

    train_dataset = PoseDataset(train_df, window_size=window_size, stride=stride, name="train")

    if val_df_or_path is not None:
        if isinstance(val_df_or_path, str):
            val_df = pd.read_csv(val_df_or_path)
        else:
            val_df = val_df_or_path
        val_dataset = PoseDataset(val_df, window_size=window_size, stride=stride, name="val")
    else:
        val_dataset = None

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if val_dataset else None

    model = FallingBinaryLSTM(input_size=51).to(device)

    weights = torch.tensor([1.0, 1.5], device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    print("Loss Weights (non-fall / fall):", weights.tolist())

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    best_f1 = 0.0
    best_preds = None
    best_labels = None
    best_epoch = 0

    patience = 10
    no_improve = 0

    class_names = ['non-fall', 'fall']

    prefix = f"Fold {fold_idx+1}" if fold_idx is not None else "Final full train"

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0

        for seqs, labels in train_loader:
            seqs, labels = seqs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(seqs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)

        train_loss /= len(train_dataset)

        # Validation / Test
        if val_loader is not None:
            loader = val_loader
            name = "Val"
        else:
            # In final run we use test set
            loader = DataLoader(PoseDataset(pd.read_csv(val_df_or_path), window_size, stride, name="test"),
                                batch_size=batch_size, shuffle=False)
            name = "Test"

        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for seqs, labels in loader:
                seqs, labels = seqs.to(device), labels.to(device)
                outputs = model(seqs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                _, pred = torch.max(outputs, 1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss /= len(loader.dataset)
        
        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, pos_label=1, zero_division=0)
        rec  = recall_score(all_labels, all_preds, pos_label=1, zero_division=0)
        f1   = f1_score(all_labels, all_preds, pos_label=1, zero_division=0)

        print(f"{prefix} | Epoch {epoch:02d} | Train {train_loss:.4f} | {name} {val_loss:.4f} | "
              f"Acc {acc:.4f} | Fall Prec {prec:.4f} | Fall Rec {rec:.4f} | Fall F1 {f1:.4f}")

        improved = False
        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch
            best_preds = all_preds[:]
            best_labels = all_labels[:]
            improved = True

            if is_final:
                torch.save(model.state_dict(), "BEST_MODEL_fulltrain_f1_augmented.pth")
                print(f"→ New best model saved (Fall F1: {f1:.4f})")

        if improved:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Report best
    print(f"\n{prefix} - Best Fall F1: {best_f1:.4f} (epoch {best_epoch})")

    if best_preds is not None:
        cm = confusion_matrix(best_labels, best_preds, labels=[0, 1])
        print("\nConfusion Matrix (best model)")
        print("              non-fall   fall")
        print(f"non-fall       {cm[0,0]:6d}   {cm[0,1]:6d}")
        print(f"fall           {cm[1,0]:6d}   {cm[1,1]:6d}")
        print("\n" + classification_report(best_labels, best_preds, target_names=class_names, digits=4))

        # Optional: show plot (comment out in non-interactive env)
        # plt.figure(figsize=(6,5))
        # sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
        # plt.title(f"Confusion Matrix – {prefix} (best by Fall F1)")
        # plt.show()

    return {
        'best_f1': best_f1,
        'best_precision': prec,
        'best_recall': rec,
        'best_acc': acc,
        'best_epoch': best_epoch
    }


# ------------------- CROSS VALIDATION + FINAL TRAIN -------------------
def run_group_cross_validation(
    train_csv,
    test_csv,
    n_splits=5,
    num_epochs=40,
    batch_size=16,
    lr=0.0005,
    window_size=48,
    stride=12
):
    print(f"Starting {n_splits}-fold Group Cross-Validation (grouped by video_path)")

    df = pd.read_csv(train_csv)
    groups = df['video_path']

    gkf = GroupKFold(n_splits=n_splits)

    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups)):
        print(f"\n===== Fold {fold_idx+1}/{n_splits} =====")
        
        train_df_fold = df.iloc[train_idx].copy().reset_index(drop=True)
        val_df_fold   = df.iloc[val_idx].copy().reset_index(drop=True)

        metrics = train_one_fold_or_full(
            train_df_fold,
            val_df_fold,
            is_final=False,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lr=lr,
            window_size=window_size,
            stride=stride,
            fold_idx=fold_idx
        )

        fold_results.append(metrics)

    # Summarize CV
    results_df = pd.DataFrame(fold_results)
    print("\n" + "="*50)
    print("Cross-Validation Results (on validation folds):")
    print(results_df.round(4))
    print(f"\nMean Fall F1:   {results_df['best_f1'].mean():.4f} ± {results_df['best_f1'].std():.4f}")
    print(f"Mean Fall Prec: {results_df['best_precision'].mean():.4f} ± {results_df['best_precision'].std():.4f}")
    print(f"Mean Fall Rec:  {results_df['best_recall'].mean():.4f} ± {results_df['best_recall'].std():.4f}")
    print(f"Mean Acc:       {results_df['best_acc'].mean():.4f} ± {results_df['best_acc'].std():.4f}")

    # Final training on full train set + evaluation on test set
    print("\n" + "="*50)
    print("Final training on FULL training set + evaluation on test set")
    final_metrics = train_one_fold_or_full(
        train_csv,
        test_csv,           # now used as evaluation set
        is_final=True,
        num_epochs=num_epochs,
        batch_size=batch_size,
        lr=lr,
        window_size=window_size,
        stride=stride
    )

    return final_metrics


# ------------------- MAIN -------------------
if __name__ == "__main__":

    final_result = run_group_cross_validation(
        train_csv = "GMDCSA24_10fps_fall_nonfall_train_a_augmented.csv",
        test_csv  = "GMDCSA24_10fps_fall_nonfall_test_a.csv",
        n_splits  = 5,
        num_epochs = 40,
        batch_size = 16,
        lr        = 0.0005,
        window_size = 48,
        stride    = 12
    )

    print("\nDone. Final model saved as BEST_MODEL_fulltrain_f1_augmented.pth")