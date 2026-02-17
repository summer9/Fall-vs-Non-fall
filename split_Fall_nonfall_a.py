import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

# -------------------------- CONFIG --------------------------
INPUT_CSV  = "GMDCSA24_yolo11pose_All_10fps_a.csv"
TRAIN_CSV  = "GMDCSA24_10fps_fall_nonfall_train_a.csv"
TEST_CSV   = "GMDCSA24_10fps_fall_nonfall_test_a.csv"

TEST_SIZE    = 0.20
RANDOM_SEED  = 42
MIN_SEGMENT_LENGTH = 5  # discard very short segments

# -------------------------- LOAD DATA --------------------------
print("Loading dataset...")
df = pd.read_csv(INPUT_CSV)

# Clean class column
df['final_class'] = df['final_class'].astype(str).str.strip()

# -------------------------- CREATE SEQUENCE IDs --------------------------
# Each sequence = consecutive frames with same class in the same video
seq_id_list = []
seq_counter = 0

for video_path, group in df.groupby('video_path'):
    labels = group['final_class'].values
    current_class = labels[0]
    start_idx = 0

    for i in range(1, len(labels)):
        if labels[i] != current_class:
            # Only keep sequences longer than MIN_SEGMENT_LENGTH
            if i - start_idx >= MIN_SEGMENT_LENGTH:
                seq_id_list.extend([seq_counter] * (i - start_idx))
                seq_counter += 1
            else:
                # short sequences are discarded
                seq_id_list.extend([-1] * (i - start_idx))
            current_class = labels[i]
            start_idx = i

    # Last segment
    if len(labels) - start_idx >= MIN_SEGMENT_LENGTH:
        seq_id_list.extend([seq_counter] * (len(labels) - start_idx))
        seq_counter += 1
    else:
        seq_id_list.extend([-1] * (len(labels) - start_idx))

df['seq_id'] = seq_id_list
df = df[df['seq_id'] != -1]  # drop very short sequences

print(f"Total sequences: {df['seq_id'].nunique()}")

# -------------------------- SPLIT SEQUENCES --------------------------
# Train/test split at sequence level 
seqs = df[['seq_id', 'final_class']].drop_duplicates()
train_seqs, test_seqs = train_test_split(
    seqs['seq_id'].values,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=seqs['final_class']  # preserve class ratio
)

df_train = df[df['seq_id'].isin(train_seqs)].copy()
df_test  = df[df['seq_id'].isin(test_seqs)].copy()

# -------------------------- SUMMARY --------------------------
def print_split_summary(df_train, df_test):
    print("="*50)
    print(f"Train sequences: {df_train['seq_id'].nunique()}")
    print(f"Test sequences : {df_test['seq_id'].nunique()}")
    print()
    print("Train segments per class:")
    print(df_train.groupby('final_class')['seq_id'].nunique())
    print("\nTest segments per class:")
    print(df_test.groupby('final_class')['seq_id'].nunique())
    print("="*50)

print_split_summary(df_train, df_test)

# -------------------------- SAVE --------------------------
df_train.to_csv(TRAIN_CSV, index=False)
df_test.to_csv(TEST_CSV, index=False)
print(f"Saved train → {TRAIN_CSV}")
print(f"Saved test  → {TEST_CSV}")
