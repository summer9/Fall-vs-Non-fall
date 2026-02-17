# Binary Fall Detection (Falling vs Non-Falling) – Full-Video Variable Length Sequences
# Dataset = 10fps pose keypoints
# → One sample = one complete video (variable length)
# → Using pack_padded_sequence to handle variable lengths
# → Best model saved based on Falling F1-score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import numpy as np
import random
import datetime
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import recall_score, f1_score, precision_score

# Set seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# random.seed(RANDOM_SEED)
# np.random.seed(RANDOM_SEED)
# torch.manual_seed(RANDOM_SEED)
# torch.cuda.manual_seed_all(RANDOM_SEED)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False

# ------------------- DATASET -------------------
class PoseDataset(Dataset):
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)

        pose_cols = [c for c in df.columns if c.endswith(('_x', '_y', '_c'))]
        assert len(pose_cols) == 51, f"Expected 51 pose columns, found {len(pose_cols)}"

        self.features = df[pose_cols].values.astype(np.float32)

        class_map = {'non-fall': 0, 'fall': 1, 'Non-Falling': 0, 'Falling': 1}
        labels_series = df['final_class'].map(class_map)
        if labels_series.isnull().any():
            raise ValueError("Unknown class found in 'final_class' column")
        self.labels = labels_series.values.astype(np.int64)

        self.sequences = []
        self.seq_labels = []
        self.lengths = []

        fall_lengths = []
        for video_path in df['video_path'].unique():
            mask = df['video_path'] == video_path
            video_features = self.features[mask]
            video_labels   = self.labels[mask]

            if len(video_features) == 0:
                continue

            # Label = 1 if ANY frame in the whole video is fall
            label = 1 if np.any(video_labels == 1) else 0

            self.sequences.append(torch.tensor(video_features, dtype=torch.float32))
            self.seq_labels.append(label)
            self.lengths.append(len(video_features))

            if label == 1:
                fall_lengths.append(len(video_features))

        if fall_lengths:
            print("Fall video lengths in this CSV (frames):", fall_lengths)
        print(f"{csv_file} → {len(self.sequences)} videos/sequences")
        print("Class distribution [non-fall, fall]:", np.bincount(self.seq_labels))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.seq_labels[idx], self.lengths[idx]


# Collate function for variable-length batching
def collate_fn(batch):
    sequences, labels, lengths = zip(*batch)

    # Sort by length descending (required for pack_padded_sequence)
    sorted_idx = np.argsort(lengths)[::-1]
    sequences = [sequences[i] for i in sorted_idx]
    labels    = torch.tensor([labels[i] for i in sorted_idx], dtype=torch.long)
    lengths   = [lengths[i] for i in sorted_idx]

    # Pad sequences to max length in batch
    padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)

    return padded, labels, torch.tensor(lengths)


# ------------------- MODEL -------------------
class FallingBinaryLSTM(nn.Module):
    def __init__(self, input_size=51, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2)
        )

    def forward(self, x, lengths):
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=True
        )
        _, (hn, _) = self.lstm(packed)
        return self.classifier(hn[-1])


# ------------------- TRAINING -------------------
def train_model(train_csv, test_csv,
                num_epochs=40,
                batch_size=16,
                lr=0.0005):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    run_name = f"fall_fullvideo_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir=f"runs/{run_name}")

    train_dataset = PoseDataset(train_csv)
    test_dataset  = PoseDataset(test_csv)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  collate_fn=collate_fn)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = FallingBinaryLSTM().to(device)

    # weight loss
    weights = torch.tensor([1.0, 0.9]).to(device)  # non-fall:1.0, fall:0.7 → reduce over-sensitivity to fall
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    best_f1 = 0.0
    best_preds = None
    best_labels = None
    patience = 10
    no_improve = 0

    class_names = ['non-fall', 'fall']

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0

        for seqs, labels, lengths in train_loader:
            seqs = seqs.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad()
            outputs = model(seqs, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)

        train_loss /= len(train_dataset)

        # ---------- VALIDATION ----------
        model.eval()
        test_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for seqs, labels, lengths in test_loader:
                seqs = seqs.to(device)
                labels = labels.to(device)
                lengths = lengths.to(device)

                outputs = model(seqs, lengths)
                loss = criterion(outputs, labels)

                test_loss += loss.item() * labels.size(0)

                _, pred = torch.max(outputs, 1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        test_loss /= len(test_dataset)

        acc = accuracy_score(all_labels, all_preds)
        fall_precision = precision_score(all_labels, all_preds, pos_label=1, zero_division=0)
        fall_recall    = recall_score(all_labels, all_preds, pos_label=1, zero_division=0)
        fall_f1        = f1_score(all_labels, all_preds, pos_label=1, zero_division=0)

        print(f"Epoch {epoch:02d} | Train {train_loss:.4f} | Test {test_loss:.4f} | "
              f"Acc {acc:.4f} | Fall Prec {fall_precision:.4f} | Fall Rec {fall_recall:.4f} | "
              f"Fall F1 {fall_f1:.4f}")

        if fall_f1 > best_f1:
            best_f1 = fall_f1
            best_preds = all_preds.copy()
            best_labels = all_labels.copy()
            torch.save(model.state_dict(), "best_model_fullvideo_f1.pth")
            print(f"→ New best model saved (Fall F1: {fall_f1:.4f})")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no F1 improvement)")
                break

        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Test", test_loss, epoch)
        writer.add_scalar("Accuracy/Test", acc, epoch)
        writer.add_scalar("Precision/Fall", fall_precision, epoch)
        writer.add_scalar("Recall/Fall", fall_recall, epoch)
        writer.add_scalar("F1/Fall", fall_f1, epoch)

    # ---------- FINAL REPORT ----------
    print("\nBest Fall F1:", round(best_f1, 4))

    cm = confusion_matrix(best_labels, best_preds, labels=[0, 1])
    print("\nConfusion Matrix")
    print("True → / Pred ↓")
    print(f"              non-fall   fall")
    print(f"non-fall       {cm[0,0]:6d}   {cm[0,1]:6d}")
    print(f"fall           {cm[1,0]:6d}   {cm[1,1]:6d}")

    print("\nClassification Report:")
    print(classification_report(best_labels, best_preds, target_names=class_names, digits=4))

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=class_names,
                yticklabels=class_names,
                cmap='Blues')
    plt.title("Confusion Matrix – Best Model (by Falling F1)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

    writer.close()
    return model


# ------------------- MAIN -------------------
if __name__ == "__main__":
    model = train_model(
        train_csv="GMDCSA24_10fps_fall_nonfall_train_a.csv",
        test_csv="GMDCSA24_10fps_fall_nonfall_test_a.csv",
        num_epochs=40,
        batch_size=16,
        lr=0.0005
    )