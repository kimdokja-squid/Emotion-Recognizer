# Speech training conversion

This repository contains converted scripts for Speech emotion recognition using TESS dataset. 

Files:

- `model.py`: Defines `SpeechEmotionTransformer` and `FeatureDataset`.
- `train.py`: Training pipeline (data loaders, training loop, plotting, saving best model and history). Also includes `extract_and_cache()` — a Wav2Vec2-based feature-extraction function.
- `test.py`: Evaluation script that loads a checkpoint and runs inference on a test features file.
- `requirements.txt`: Python packages used by the scripts.

Overall flow

- Feature extraction: audio files are loaded and resampled to 16 kHz; short/silent sections are trimmed using an energy threshold. Features are extracted with `facebook/wav2vec2-base-960h` using the model's `last_hidden_state` per frame and cached to a `.pt` file.
- Dataset preparation: extracted features are padded to a common length and an attention mask is built (`1` for valid frames, `0` for padding). The saved file contains `{'x': padded_features, 'm': attention_mask, 'y': labels}`.
- Model: features are passed through a temporal `TransformerEncoder` (d_model=768, nhead=8) to model temporal context.
- Classification head: pooled transformer outputs (masked mean pooling) go to a feed-forward classifier (768 → 256 → dropout → num_labels) that predicts emotion classes.
- Training: standard supervised training with `CrossEntropyLoss(label_smoothing=0.1)`, `Adam(lr=1e-4, weight_decay=1e-4)`, and `ReduceLROnPlateau` scheduler. Best checkpoint and training history are saved.

Important notes

- Feature extraction uses `Wav2Vec2Processor` and `Wav2Vec2Model` from `transformers` and `torchaudio` for audio I/O and resampling.
- Preprocessing: audio is resampled to 16 kHz and silence trimming uses an energy threshold (~1% of max energy) before passing to Wav2Vec2.
- Outputs and locations:
	- Training history: `models/speech_pipeline/training_history.pt`
	- Plots: `results/plots/` (training curves, confusion matrices)
	- Metrics table: `results/speech_metrics.txt`
    - Test confusion matrix: `results_test/plots/test_confusion_matrix.png`
- `extract_and_cache(df, output_path)` is provided in `train.py` to create `.pt` feature caches from a DataFrame with `path` and `label` columns.
- Device: code will use CUDA when available; otherwise CPU.
- Data can be downloaded from Kaggle (TESS dataset)
Usage

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Prepare data files:
- `train_split.csv`: This is the training split
- `train_features.pt`: Training features from Wav2Vec2
- `val_features.pt`: Val features from Wav2Vec2
- `test_features.pt`: Test features from Wav2Vec2

3. Run training:

```bash
python train.py
```

4. Run testing:

```bash
python test.py
```