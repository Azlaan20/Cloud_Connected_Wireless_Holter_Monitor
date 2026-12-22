# Cloud-Connected Wireless Holter Monitor: ECG heartbeat classification

A neural network and a Random Forest that sort single ECG heartbeats into normal and abnormal. This is the code behind our 2023 preprint ([arXiv:2310.13965](https://arxiv.org/abs/2310.13965)), corrected in December 2026.

<p align="center">
  <img src="confusion_matrix_test.png" width="560" alt="Confusion matrix of the neural network on the test data">
</p>

## Results

Same test set for both models: 4364 real heartbeats, not used in training.

| Model | Accuracy | Balanced accuracy | AUC |
|---|---|---|---|
| Always guessing "abnormal" | 72.2 % | 50.0 % | 0.5 |
| Neural network (6 dense layers) | 93.8 % | 94.2 % | 0.987 |
| Random Forest | 96.6 % | 96.2 % | 0.992 |

**These values are probably too good.** The data has no patient numbers, so heartbeats of one patient can be in both training and test set. Expect lower values for new patients.

## What was corrected

The structure, the network and its training settings are from 2023. These errors were fixed:

1. A health survey of other people was joined to the heartbeats. It is removed.
2. The label column was among the inputs.
3. The filter ran across different heartbeats. It now runs along each one, with the correct sampling rate of 125 Hz.
4. The features were calculated over all heartbeats at once. They are now calculated per heartbeat.
5. SMOTE and scaling came before the split. They now use the training data only.
6. The class names in the confusion matrices were swapped.

The results of the 2023 version and its comparison with cardiologists are no longer valid. The untouched version is in `original_2023`.

## Data

`ptbdb_normal.csv` and `ptbdb_abnormal.csv` from the Kaggle ECG Heartbeat Categorization Dataset, which is based on the PTB Diagnostic ECG Database. After removing duplicates: 14,545 heartbeats with 187 samples each. The files are not included. Put them next to the notebook.

## Usage

```
pip install tensorflow scikit-learn imbalanced-learn pandas scipy matplotlib seaborn joblib
```

Then run `Cloud-Based Holter Monitor Code.ipynb` from top to bottom. It takes about 7 minutes on two CPU cores.

## Limits

- One dataset, one random split, no patient-level test.
- Not a diagnosis and not a medical device.
- The model was not part of the 2025 Holter monitor hardware.

## Contributors

- Azlaan Ranjha: model, data pipeline, README
- Laiba Jabbar
- Osaid Ahmed

AI-assisted programming tools were used for the 2026 corrections.
