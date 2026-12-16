import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

from itertools import product

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    accuracy_score,
    roc_auc_score
)


############################################
# Reproducibility and device
############################################

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


############################################
# Dataset
############################################

class SequenceDataset(Dataset):

    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = torch.tensor(
            self.sequences[idx],
            dtype=torch.float32
        )
        label = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )
        return seq, label


############################################
# One-hot encoding
############################################

nucleotides = {
    "A": [1, 0, 0, 0],
    "C": [0, 1, 0, 0],
    "G": [0, 0, 1, 0],
    "T": [0, 0, 0, 1],
    "N": [0, 0, 0, 0]
}


def one_hot_encode(sequences, seq_length=600):
    encoded_sequences = []

    for seq in sequences:
        seq = str(seq).upper()

        encoded = np.array(
            [
                nucleotides.get(
                    base,
                    [0, 0, 0, 0]
                )
                for base in seq
            ],
            dtype=np.float32
        ).reshape(-1, 4)

        # Pad shorter sequences with zeros
        if len(encoded) < seq_length:
            padding = np.zeros(
                (seq_length - len(encoded), 4),
                dtype=np.float32
            )
            encoded = np.vstack(
                [encoded, padding]
            )
        # Truncate longer sequences
        else:
            encoded = encoded[:seq_length]

        encoded_sequences.append(encoded)

    return np.array(
        encoded_sequences,
        dtype=np.float32
    )


def reverse_complement_onehot(X):
    """
    Reverse complement of one-hot sequences with A,C,G,T column order.
    Reversing the position axis reverses the sequence, and reversing the
    channel axis swaps A<->T and C<->G.
    Works on numpy arrays [N, L, 4].
    """
    return np.ascontiguousarray(X[:, ::-1, ::-1])


def reverse_complement_tensor(x):
    """Same as above for torch tensors [batch, L, 4]."""
    return torch.flip(x, dims=[1, 2])


############################################
# Attention layer
############################################

class Attention1D(nn.Module):

    def __init__(self, input_dim):
        super().__init__()
        self.attn = nn.Linear(input_dim, 1)

    def forward(self, x):
        # x: [batch, seq_len, input_dim]
        weights = self.attn(x)
        weights = torch.softmax(weights, dim=1)
        out = torch.sum(x * weights, dim=1)
        return out, weights


############################################
# CNN + Attention model
# (architecture unchanged so saliency scripts
#  can still load best_model.pth)
############################################

class SequenceModelWithAttention(nn.Module):

    def __init__(self, conv_dropout=0.4, fc_dropout=0.5,
                 kernel_size=10, channels1=64, channels2=128, hidden_dim=64):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=4,
            out_channels=channels1,
            kernel_size=kernel_size
        )
        self.bn1 = nn.BatchNorm1d(channels1)
        self.pool1 = nn.MaxPool1d(2)
        self.dropout1 = nn.Dropout(conv_dropout)

        self.conv2 = nn.Conv1d(
            in_channels=channels1,
            out_channels=channels2,
            kernel_size=kernel_size
        )
        self.bn2 = nn.BatchNorm1d(channels2)
        self.pool2 = nn.MaxPool1d(2)
        self.dropout2 = nn.Dropout(conv_dropout)

        self.attn = Attention1D(channels2)

        self.fc1 = nn.Linear(channels2, hidden_dim)
        self.dropout_fc = nn.Dropout(fc_dropout)
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        # [batch, sequence length, channels] -> [batch, channels, sequence length]
        x = x.permute(0, 2, 1)

        x = self.pool1(
            F.relu(
                self.bn1(self.conv1(x))
            )
        )
        x = self.dropout1(x)

        x = self.pool2(
            F.relu(
                self.bn2(self.conv2(x))
            )
        )
        x = self.dropout2(x)

        # [batch, channels, sequence length] -> [batch, sequence length, channels]
        x = x.permute(0, 2, 1)

        x, attn_weights = self.attn(x)

        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.output(x)

        return x, attn_weights


def predict_logits(model, inputs, use_rc=True):
    """
    Logits for a batch. With use_rc=True, averages the logits of the
    forward strand and its reverse complement (strand-symmetric prediction).
    """
    logits, _ = model(inputs)
    if use_rc:
        rc_logits, _ = model(reverse_complement_tensor(inputs))
        logits = (logits + rc_logits) / 2
    return logits


############################################
# Simple k-mer baseline
############################################

def kmer_features(sequences, k=3):
    """GC content plus normalized k-mer frequencies for each sequence."""
    kmers = ["".join(p) for p in product("ACGT", repeat=k)]
    index = {kmer: i for i, kmer in enumerate(kmers)}

    features = np.zeros((len(sequences), len(kmers) + 1), dtype=np.float32)

    for row, seq in enumerate(sequences):
        seq = str(seq).upper()
        total = 0
        for i in range(len(seq) - k + 1):
            j = index.get(seq[i:i + k])
            if j is not None:
                features[row, j] += 1
                total += 1
        if total > 0:
            features[row, :-1] /= total

        acgt = sum(seq.count(b) for b in "ACGT")
        features[row, -1] = (
            (seq.count("G") + seq.count("C")) / acgt if acgt > 0 else 0.0
        )

    return features


def run_kmer_baseline(train_seqs, y_train, test_seqs, y_test, k=3, seed=42):
    """
    Logistic regression on GC content + k-mer frequencies.
    If this gets close to the CNN, the WT/KO difference is mostly
    sequence composition rather than specific motifs.
    """
    X_tr = kmer_features(train_seqs, k=k)
    X_te = kmer_features(test_seqs, k=k)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=seed)
    )
    clf.fit(X_tr, y_train)

    probs = clf.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return accuracy_score(y_test, preds), roc_auc_score(y_test, probs)


############################################
# Main training function
############################################

def train_cnn_attention(
    wt_file,
    ko_file,
    output_dir,
    validation_chromosomes=("chr4", "chr5"),
    test_chromosomes=("chr6", "chr7"),
    epochs=100,
    batch_size=16,
    learning_rate=3e-4,
    weight_decay=1e-2,
    conv_dropout=0.4,
    fc_dropout=0.5,
    patience=15,
    sequence_length=600,
    seed=42,
    rc_augment=True,
    run_baseline=True,
    kernel_size=10,
    channels1=64,
    channels2=128,
    hidden_dim=64,
    lr_patience=5,
    lr_factor=0.5,
    class_names=("KO", "WT")
):
    ########################################
    # Create output directory
    ########################################

    os.makedirs(output_dir, exist_ok=True)
    set_seed(seed)

    ########################################
    # Load WT and KO data
    ########################################

    wt_df = pd.read_csv(wt_file)
    ko_df = pd.read_csv(ko_file)

    wt_df = wt_df.rename(columns={"chr": "chrom"})
    ko_df = ko_df.rename(columns={"chr": "chrom"})

    required_columns = ["chrom", "sequence"]
    for column in required_columns:
        if column not in wt_df.columns:
            raise ValueError(f"WT file is missing column: {column}")
        if column not in ko_df.columns:
            raise ValueError(f"KO file is missing column: {column}")

    # KO = 0, WT = 1
    wt_df["label"] = 1
    ko_df["label"] = 0

    wt_df = wt_df.dropna(subset=["sequence", "chrom"]).copy()
    ko_df = ko_df.dropna(subset=["sequence", "chrom"]).copy()

    ########################################
    # Balance WT and KO classes
    ########################################

    n = min(len(wt_df), len(ko_df))
    if n == 0:
        raise ValueError("No WT or KO sequences available.")

    wt_df = wt_df.sample(n=n, random_state=seed)
    ko_df = ko_df.sample(n=n, random_state=seed)

    df = pd.concat([wt_df, ko_df], ignore_index=True)

    ########################################
    # Chromosome-level data partitioning
    ########################################

    if isinstance(validation_chromosomes, str):
        validation_chromosomes = [validation_chromosomes]
    validation_chromosomes = list(validation_chromosomes)
    test_chromosomes = list(test_chromosomes)

    if set(validation_chromosomes).intersection(set(test_chromosomes)):
        raise ValueError("Validation and test chromosomes overlap.")

    excluded_chromosomes = validation_chromosomes + test_chromosomes

    train_df = df[~df["chrom"].isin(excluded_chromosomes)].copy()
    val_df = df[df["chrom"].isin(validation_chromosomes)].copy()
    test_df = df[df["chrom"].isin(test_chromosomes)].copy()

    if len(train_df) == 0:
        raise ValueError("Training set is empty.")
    if len(val_df) == 0:
        raise ValueError("Validation set is empty.")
    if len(test_df) == 0:
        raise ValueError("Test set is empty.")

    print("\nValidation chromosomes:", ", ".join(validation_chromosomes))
    print("Test chromosomes:", ", ".join(test_chromosomes))

    for name, subset in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:
        class_counts = subset["label"].value_counts()
        print(f"\n{name} set:")
        print("Number of sequences:", len(subset))
        print("KO sequences:", int(class_counts.get(0, 0)))
        print("WT sequences:", int(class_counts.get(1, 0)))

        if set(subset["label"].unique()) != {0, 1}:
            raise ValueError(
                f"{name} set does not contain both WT and KO classes. "
                "Choose a different chromosome partition."
            )

    ########################################
    # One-hot encoding & DataLoaders
    ########################################

    X_train = one_hot_encode(train_df["sequence"].values, seq_length=sequence_length)
    y_train = train_df["label"].values

    X_val = one_hot_encode(val_df["sequence"].values, seq_length=sequence_length)
    y_val = val_df["label"].values

    X_test = one_hot_encode(test_df["sequence"].values, seq_length=sequence_length)
    y_test = test_df["label"].values

    # Reverse-complement augmentation (training set only)
    if rc_augment:
        X_train = np.concatenate([X_train, reverse_complement_onehot(X_train)])
        y_train = np.concatenate([y_train, y_train])
        print(
            f"\nReverse-complement augmentation: "
            f"training set doubled to {len(X_train)} sequences"
        )

    train_dataset = SequenceDataset(X_train, y_train)
    val_dataset = SequenceDataset(X_val, y_val)
    test_dataset = SequenceDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    ########################################
    # k-mer baseline
    ########################################

    baseline_acc = None
    baseline_auc = None

    if run_baseline:
        print("\nRunning GC + 3-mer logistic regression baseline...")
        baseline_acc, baseline_auc = run_kmer_baseline(
            train_df["sequence"].values,
            train_df["label"].values,
            test_df["sequence"].values,
            y_test,
            k=3,
            seed=seed
        )
        print(f"Baseline test accuracy: {baseline_acc:.4f}")
        print(f"Baseline test AUC: {baseline_auc:.4f}")

    ########################################
    # Model, optimizer, scheduler, loss
    ########################################

    model = SequenceModelWithAttention(
        conv_dropout=conv_dropout,
        fc_dropout=fc_dropout,
        kernel_size=kernel_size,
        channels1=channels1,
        channels2=channels2,
        hidden_dim=hidden_dim
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_factor,
        patience=lr_patience
    )

    use_amp = torch.cuda.is_available()
    scaler = GradScaler("cuda", enabled=use_amp)

    ########################################
    # Checkpointing & early stopping
    ########################################

    model_path = os.path.join(output_dir, "best_model.pth")

    best_val_loss = float("inf")
    best_val_acc_at_best_loss = 0.0
    best_val_acc_overall = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    train_acc_history = []
    val_acc_history = []
    train_loss_history = []
    val_loss_history = []

    ########################################
    # Training loop
    ########################################

    for epoch in range(epochs):

        # --- Training ---
        model.train()
        correct_train = 0
        total_train = 0
        running_train_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with autocast("cuda", enabled=use_amp):
                outputs, _ = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_train_loss += loss.item()
            _, predicted = torch.max(outputs, dim=1)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)

        train_acc = correct_train / total_train
        train_loss = running_train_loss / len(train_loader)

        # --- Validation (strand-averaged) ---
        model.eval()
        correct_val = 0
        total_val = 0
        running_val_loss = 0.0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                with autocast("cuda", enabled=use_amp):
                    outputs = predict_logits(model, inputs, use_rc=rc_augment)
                    loss = criterion(outputs, labels)

                running_val_loss += loss.item()
                _, predicted = torch.max(outputs, dim=1)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)

        val_acc = correct_val / total_val
        val_loss = running_val_loss / len(val_loader)

        scheduler.step(val_loss)

        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)
        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        if val_acc > best_val_acc_overall:
            best_val_acc_overall = val_acc

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        # Save best model based on lowest validation loss
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_val_acc_at_best_loss = val_acc
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), model_path)
        else:
            epochs_without_improvement += 1
            if patience is not None and epochs_without_improvement >= patience:
                print(
                    f"\nEarly stopping triggered at epoch {epoch + 1} "
                    f"(no validation loss improvement for {patience} epochs)."
                )
                break

    actual_epochs = len(train_acc_history)

    print("\nTraining completed.")
    print("Best epoch (lowest val loss):", best_epoch)
    print("Best validation loss:", round(best_val_loss, 4))
    print("Validation accuracy at best val loss:", round(best_val_acc_at_best_loss, 4))
    print("Peak validation accuracy across run:", round(best_val_acc_overall, 4))
    print("Best model saved:", model_path)

    ########################################
    # Plots
    ########################################

    epoch_range = range(1, actual_epochs + 1)

    accuracy_plot_path = os.path.join(output_dir, "accuracy.png")
    plt.figure(figsize=(10, 5))
    plt.plot(epoch_range, train_acc_history, label="Training Accuracy")
    plt.plot(epoch_range, val_acc_history, label="Validation Accuracy")
    plt.scatter(
        best_epoch,
        best_val_acc_at_best_loss,
        color="red",
        label=f"Best Checkpoint (Epoch {best_epoch}): {best_val_acc_at_best_loss * 100:.2f}%"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid()
    plt.savefig(accuracy_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    loss_plot_path = os.path.join(output_dir, "loss.png")
    plt.figure(figsize=(10, 5))
    plt.plot(epoch_range, train_loss_history, label="Training Loss")
    plt.plot(epoch_range, val_loss_history, label="Validation Loss")
    plt.scatter(
        best_epoch,
        best_val_loss,
        color="red",
        label=f"Min Val Loss (Epoch {best_epoch}): {best_val_loss:.4f}"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid()
    plt.savefig(loss_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    ########################################
    # Independent test evaluation (strand-averaged)
    ########################################

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = predict_logits(model, inputs, use_rc=rc_augment)
            probs = torch.softmax(outputs.float(), dim=1)[:, 1]
            _, predicted = torch.max(outputs, dim=1)
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    test_acc = accuracy_score(all_labels, all_preds)
    test_auc = roc_auc_score(all_labels, all_probs)

    print("\nIndependent test results")
    print("CNN test accuracy:", round(test_acc, 4))
    print("CNN test AUC:", round(test_auc, 4))
    if baseline_acc is not None:
        print("k-mer baseline test accuracy:", round(baseline_acc, 4))
        print("k-mer baseline test AUC:", round(baseline_auc, 4))

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    confusion_matrix_path = os.path.join(output_dir, "confusion_matrix.png")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix - Independent Test Set")
    plt.savefig(confusion_matrix_path, dpi=300, bbox_inches="tight")
    plt.close()

    report_text = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1],
        target_names=class_names,
        zero_division=0
    )
    report_dict = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1],
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    classification_report_path = os.path.join(output_dir, "classification_report.txt")
    with open(classification_report_path, "w") as f:
        f.write("Classification Report - Independent Test Set\n\n")
        f.write(report_text)
        f.write(f"\nIndependent test accuracy: {test_acc:.4f}\n")
        f.write(f"Independent test AUC: {test_auc:.4f}\n")
        if baseline_acc is not None:
            f.write(f"k-mer baseline test accuracy: {baseline_acc:.4f}\n")
            f.write(f"k-mer baseline test AUC: {baseline_auc:.4f}\n")
        f.write(f"Validation accuracy at best val loss: {best_val_acc_at_best_loss:.4f}\n")
        f.write(f"Peak validation accuracy: {best_val_acc_overall:.4f}\n")
        f.write(f"Best validation loss: {best_val_loss:.4f}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Validation chromosomes: {', '.join(validation_chromosomes)}\n")
        f.write(f"Test chromosomes: {', '.join(test_chromosomes)}\n")
        f.write(f"Learning rate: {learning_rate}\n")
        f.write(f"Reverse-complement augmentation: {rc_augment}\n")
        f.write(f"Seed: {seed}\n")

    print("\nClassification Report - Independent Test Set:\n")
    print(report_text)

    ########################################
    # Save training history
    ########################################

    history_df = pd.DataFrame({
        "epoch": list(epoch_range),
        "training_accuracy": train_acc_history,
        "validation_accuracy": val_acc_history,
        "training_loss": train_loss_history,
        "validation_loss": val_loss_history
    })
    history_path = os.path.join(output_dir, "training_history.csv")
    history_df.to_csv(history_path, index=False)

    return {
        "model_path": model_path,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "validation_accuracy_at_best_loss": best_val_acc_at_best_loss,
        "peak_validation_accuracy": best_val_acc_overall,
        "independent_test_accuracy": test_acc,
        "independent_test_auc": test_auc,
        "baseline_test_accuracy": baseline_acc,
        "baseline_test_auc": baseline_auc,
        "accuracy_plot_path": accuracy_plot_path,
        "loss_plot_path": loss_plot_path,
        "confusion_matrix_path": confusion_matrix_path,
        "classification_report_path": classification_report_path,
        "classification_report": report_dict,
        "train_acc_history": train_acc_history,
        "val_acc_history": val_acc_history,
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "history_path": history_path
    }


############################################
# Run the model
############################################

if __name__ == "__main__":
    results = train_cnn_attention(
        wt_file="RelaWT600.csv",
        ko_file="RelaKO600.csv",
        output_dir="WTKO_CNN_RelA_results",
        validation_chromosomes=("chr4", "chr5"),
        test_chromosomes=("chr6", "chr7"),
        epochs=100,
        batch_size=16,
        learning_rate=3e-4,
        weight_decay=1e-2,
        conv_dropout=0.4,
        fc_dropout=0.5,
        patience=15,
        sequence_length=600,
        seed=42,
        rc_augment=True,
        run_baseline=True
    )

    print("\nFinal results:")
    print("Best epoch:", results["best_epoch"])
    print("Best validation loss:", results["best_validation_loss"])
    print("Validation accuracy at best loss:", results["validation_accuracy_at_best_loss"])
    print("Peak validation accuracy:", results["peak_validation_accuracy"])
    print("Independent test accuracy:", results["independent_test_accuracy"])
    print("Independent test AUC:", results["independent_test_auc"])
    print("Baseline test accuracy:", results["baseline_test_accuracy"])
