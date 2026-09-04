# Cloud-Connected Wireless Holter Monitor

This repository contains the ECG-analysis work associated with the **Cloud-Connected Wireless Holter Monitor with Neural-Network-Based ECG Analysis** project.

The project combines portable ECG acquisition, cloud-connected monitoring, signal processing, and machine-learning-based ECG analysis. It was developed as a low-cost remote cardiac-monitoring concept and is associated with the 2023 arXiv publication:

**Cloud-Connected Wireless Holter Monitor with NN-based ECG Analysis**  
https://arxiv.org/abs/2310.13965

## Project scope

The system work covers:

- ECG acquisition and preprocessing
- ECG signal filtering and visualization
- feature/data preparation for machine-learning analysis
- neural-network-based ECG classification
- evaluation of model performance
- cloud-connected/remote-monitoring workflow concepts

The reported model performance in the project work is approximately **88% classification accuracy**. This repository does not make a clinical-performance claim beyond the evaluation reported in the associated project/publication.

<p align="center">
  <img src="dataset-cover.jpg" width="400" alt="ECG dataset overview">
</p>

<p align="center">
  <img src="output.png" width="500" alt="Model output">
</p>

## Repository contents

- `Cloud-Based Holter Monitor Code.ipynb` — main Jupyter notebook containing the analysis workflow
- `Cloud-Based Holter Monitor Code.html` — exported HTML version of the notebook
- `Cloud-Based Holter Monitor Code.pdf` — PDF export for convenient review
- `dataset-cover.jpg` — project/dataset illustration
- `output.png` — model/result visualization

## Technical stack

The analysis uses Python-based scientific-computing and machine-learning tooling, including:

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- scikit-learn
- Matplotlib
- Jupyter Notebook

## Reproducing the analysis

Open `Cloud-Based Holter Monitor Code.ipynb` in Jupyter Notebook or JupyterLab and run the cells in order after installing the required Python dependencies and obtaining the dataset used by the project.

The repository currently contains the analysis notebook and exported results rather than a fully packaged Python application. A future reproducibility improvement would be to add a pinned environment file and explicit dataset acquisition instructions.

## Contributors

- Azlaan Ranjha
- Laiba Jabbar
- Osaid Ahmad

## Research use

This repository is an engineering/research project and is **not a medical device or clinical diagnostic tool**. Results should not be used for clinical decision-making.
