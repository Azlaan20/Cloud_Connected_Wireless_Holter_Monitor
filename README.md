# Cloud-Connected Wireless Holter Monitor: ECG heartbeat classification

[![CI](https://github.com/Azlaan20/Cloud_Connected_Wireless_Holter_Monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/Azlaan20/Cloud_Connected_Wireless_Holter_Monitor/actions/workflows/ci.yml)

A small neural network that sorts single ECG heartbeats into normal and abnormal. I started it in 2023 for our preprint on a wireless Holter monitor ([arXiv:2310.13965](https://arxiv.org/abs/2310.13965)). In December 2026 I corrected its errors, replaced the oversized network and tested it more strictly.

<p align="center">
  <img src="results/confusion_matrix.png" width="430" alt="Confusion matrix of the neural network in the strict test">
</p>

## At a glance

| | |
|---|---|
| **Goal** | Sort single ECG heartbeats into normal and abnormal |
| **My role** | Wrote the first version in 2023, corrected and rebuilt it in 2026 with AI-assisted programming tools |
| **Result** | 98.1 % balanced accuracy with similar heartbeats kept together, 93.2 % in a harder test. Expect lower values for new patients |
| **What I learned** | A much smaller network and a fair data split that exposes overfitting |
| **Technology stack** | Python, TensorFlow, scikit-learn, GitHub Actions |

## Results

Balanced accuracy, which counts both classes equally. Always guessing "abnormal" gives 50 %.

| Test (balanced accuracy) | Neural network, training data | Neural network, test data (95 % interval) | Random Forest, test data |
|---|---|---|---|
| Random split (easiest) | 99.5 % | **98.7 %** (98.2 to 99.1) | 96.2 % |
| Strict: lookalike heartbeats kept together, 400 groups | 99.4 % | **98.1 %** (96.9 to 99.0) | 95.0 % |
| Hard: only 50 coarse groups | 99.5 % | **93.2 %** (88.6 to 96.6) | 87.6 % |

**What this means for new patients:** the public files hold no patient numbers, so none of these tests is a true test on new patients. The scores fall as the test data looks less like the training data. For new patients, expect the level of the hard test or lower.

In the hard test, the network finds 96.3 % of the abnormal heartbeats and raises a false alarm for 9.9 % of the normal ones. Two more random seeds gave 97.6 % and 98.0 % in the strict test, and 93.4 % and 93.9 % in the hard test.

## How it works

1. **Clean:** remove duplicates and check the files.
2. **Filter:** 50 Hz Butterworth low-pass along each heartbeat, without phase shift.
3. **Describe:** seven spectral and statistical features per heartbeat.
4. **Split:** group lookalike heartbeats without using the labels, then keep each group on one side.
5. **Balance:** SMOTE on the training data only.
6. **Train:** three small convolution layers for the waveform, joined with the features. About 30,000 weights, with dropout, L2 regularization and early stopping.
7. **Compare:** a Random Forest on the same data.

<p align="center">
  <img src="results/learning_curve.png" width="520" alt="Training and validation loss fall together">
</p>

The settings were chosen by cross-validation inside the training data of the strict test.

## Usage

Python 3.11 or newer. Put the two data files into `data/` first, see [data/README.md](data/README.md).

```
pip install .
holter-ecg train
holter-ecg predict beats.csv
```

`train` runs all three tests in about 8 minutes on two CPU cores and saves the network to `model/`. `predict` expects 187 samples per row at 125 Hz, scaled from 0 to 1 and starting at the R peak, like the training data.

The notebook [ECG_Heartbeat_Classification.ipynb](notebooks/ECG_Heartbeat_Classification.ipynb) explains every step with plots. Tests: `pip install ".[dev]"`, then `pytest`.

## What was wrong in 2023

| Error | Now |
|---|---|
| A health survey of other people was joined to the heartbeats | Removed |
| The label column was among the inputs | Removed |
| The filter ran across different heartbeats, with a wrong sampling rate | Runs along each heartbeat at 125 Hz |
| Features were calculated over all heartbeats at once | Calculated per heartbeat |
| SMOTE and scaling came before the split | Fitted on the training data only |
| 2.9 million weights for about 10,000 heartbeats | About 30,000 weights |

The accuracy in the 2023 preprint and its comparison with cardiologists are therefore no longer valid. The untouched notebook is in [original_2023](original_2023).

## Limits

- One public data source and no patient numbers. The next step is a test on data with patient numbers, such as PTB-XL.
- The zeros at the end of each row show how long the heartbeat was, and so the heart rate. The network may partly use that.
- Not tested on recordings from our own Holter hardware.
- A study project. Not a medical device and not for diagnosis.

## Contributors

- Azlaan Ranjha: code, model, documentation
- Laiba Jabbar and Osaid Ahmed: co-authors of the 2023 preprint

AI-assisted programming tools were used for the 2026 version.

## License

Code: MIT, see [LICENSE](LICENSE). The data keeps the licence of its source.
