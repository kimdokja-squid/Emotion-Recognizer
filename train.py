import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2Model

from model import SpeechEmotionTransformer, FeatureDataset


def get_class_names(csv_path="data/train_split.csv"):
    df = pd.read_csv(csv_path)
    class_names = df.groupby('label')['emotion_name'].first().sort_index().tolist()
    return class_names


def plot_training_history(history, save_path="results/training_curves.png"):
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()

    axes[2].plot(epochs, history['learning_rates'], 'g-', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path="results/confusion_matrix.png"):
    plt.figure(figsize=(10, 8))
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f'{cm[i, j]}\n({cm_percent[i, j]:.1f}%)'

    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})

    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix - Speech Emotion Recognition')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def extract_and_cache(df, output_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device).eval()

    all_features, all_labels = [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Features"):
        waveform, sr = torchaudio.load(row['path'])
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)

        # Trim silence (Preprocessing)
        energy = waveform.abs().squeeze()
        mask = energy > (energy.max() * 0.01)
        if mask.any():
            indices = torch.where(mask)[0]
            waveform = waveform[:, indices[0]:indices[-1]+1]

        inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_values.to(device)

        with torch.no_grad():
            features = model(inputs).last_hidden_state.squeeze(0).cpu()

        all_features.append(features)
        all_labels.append(row['label'])

    # Pad sequences & Create Attention Mask
    padded_x = torch.nn.utils.rnn.pad_sequence(all_features, batch_first=True)
    attention_mask = torch.zeros(padded_x.shape[:2])
    for i, f in enumerate(all_features):
        attention_mask[i, :f.shape[0]] = 1

    torch.save({'x': padded_x, 'm': attention_mask, 'y': torch.tensor(all_labels)}, output_path)


def save_metrics_table(history, class_names, cm, save_path="results/speech_metrics.txt"):
    with open(save_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("SPEECH-ONLY EMOTION RECOGNITION RESULTS\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Best Validation Accuracy: {max(history['val_acc']):.4f}\n")
        f.write(f"Final Training Accuracy: {history['train_acc'][-1]:.4f}\n")
        f.write(f"Final Validation Accuracy: {history['val_acc'][-1]:.4f}\n\n")

        f.write("-" * 60 + "\n")
        f.write("PER-CLASS ACCURACY\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Emotion':<20} {'Accuracy':<10} {'Correct':<10} {'Total':<10}\n")
        f.write("-" * 60 + "\n")

        for i, emotion in enumerate(class_names):
            correct = cm[i, i]
            total = cm[i, :].sum()
            accuracy = correct / total if total > 0 else 0
            f.write(f"{emotion:<20} {accuracy:<10.4f} {correct:<10} {total:<10}\n")

    print(f"Metrics table saved to {save_path}")


def run_training():
    class_names = get_class_names("data/train_split.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(FeatureDataset("train_features.pt"), batch_size=32, shuffle=True)
    val_loader = DataLoader(FeatureDataset("val_features.pt"), batch_size=32)

    model = SpeechEmotionTransformer(num_labels=len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_val_acc = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'learning_rates': []}

    epoch_num = 30
    for epoch in range(epoch_num):
        model.train()
        total_loss, correct = 0, 0

        for x, m, y in train_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x, m)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()

        train_loss = total_loss / len(train_loader)
        train_acc = correct / len(train_loader.dataset)

        # Validation
        model.eval()
        val_correct = 0
        val_total_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for x, m, y in val_loader:
                x, m, y = x.to(device), m.to(device), y.to(device)
                logits = model(x, m)
                loss = criterion(logits, y)

                val_total_loss += loss.item()
                preds = logits.argmax(1)
                val_correct += (preds == y).sum().item()

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        val_loss = val_total_loss / len(val_loader)
        val_acc = val_correct / len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])

        print(f"Epoch {epoch+1:02d}/{epoch_num} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'confusion_matrix': confusion_matrix(all_labels, all_preds),
                'class_names': class_names
            }, "models/speech_pipeline/best_speech_model.pt")
            print(f"  → New best model saved! (Val Acc: {val_acc:.4f})")

        scheduler.step(val_acc)

    torch.save(history, "models/speech_pipeline/training_history.pt")

    return history, class_names


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)
    os.makedirs("models/speech_pipeline", exist_ok=True)

    history, class_names = run_training()

    plot_training_history(history, save_path="results/plots/speech_training_curves.png")

    checkpoint = torch.load("models/speech_pipeline/best_speech_model.pt", map_location='cpu')
    cm = checkpoint['confusion_matrix']

    plot_confusion_matrix(cm, class_names, save_path="results/plots/speech_confusion_matrix.png")

    save_metrics_table(history, class_names, cm, save_path="results/speech_metrics.txt")

    print("\n✓ All results saved!")
