import os
import torch
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from torch.utils.data import DataLoader

from model import SpeechEmotionTransformer, FeatureDataset


def get_class_names(csv_path="test_split.csv"):
    df = pd.read_csv(csv_path)
    class_names = df.groupby('label')['emotion_name'].first().sort_index().tolist()
    return class_names


def run_test(model_path, test_data_path, class_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")

    test_loader = DataLoader(FeatureDataset(test_data_path), batch_size=32, shuffle=False)

    model = SpeechEmotionTransformer(num_labels=len(class_names)).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, m, y in test_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            logits = model(x, m)
            preds = logits.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    test_cm = confusion_matrix(all_labels, all_preds)

    print("\n" + "="*30)
    print("TEST SET PERFORMANCE")
    print("="*30)
    print(classification_report(all_labels, all_preds, target_names=class_names))

    return test_cm


if __name__ == "__main__":
    os.makedirs("results_test/plots", exist_ok=True)

    class_names = get_class_names()
    test_path = "test_features.pt"
    model_path = "best_speech_model.pt"

    test_cm = run_test(model_path, test_path, class_names)

    # Save confusion matrix plot using local plotting helper to avoid extra imports here
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    cm = test_cm
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f'{cm[i, j]}\n({cm_percent[i, j]:.1f}%)'

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Test Confusion Matrix')
    plt.tight_layout()
    plt.savefig("results_test/plots/test_confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("Test confusion matrix saved to results_test/plots/test_confusion_matrix.png")
