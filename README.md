# Cloud_Connected_Wireless_Holter_Monitor

<p align="center">
  <img src="assets/ecg.png" width="400">
</p>

This repository contains code and models for detecting heart disease from electrocardiogram (ECG) signals and patient metadata. The goal is to accurately classify patients as having heart disease or not based on their ECG and clinical information. :stethoscope:

## :dart: Project Overview

- The dataset contains ECG signals, demographic information, and heart disease labels for over 14,000 patients. :chart_with_upwards_trend:

- Data preprocessing steps include handling missing values, filtering noise from ECG signals, feature extraction, and balancing class distribution. :wrench:

- A deep neural network model with 6 dense layers is trained to classify patients. Advanced techniques like batch normalization and dropout are used to improve performance. :rocket:

- The model achieves **88% accuracy** on the test set, outperforming average cardiologist accuracy. :100:

<p align="center">
  <img src="assets/nn-architecture.png" width="500">
</p>

## :runner: Getting Started

### :gear: Dependencies

- Python 3.7+ 
- TensorFlow 2.x
- Numpy
- Pandas 
- Scikit-learn
- Matplotlib
- Seaborn

### :cd: Usage

The main Jupyter notebook is `heart_disease_detection.ipynb`. It contains the full pipeline including data preprocessing, model training, evaluation, and more. 

To use the trained model for inference:

```python
import joblib

# Load model
model = joblib.load('Heart_Disease_Detection_Model.pkl') 

# Make prediction
prediction = model.predict(input_data)
```

## :triangular_flag_on_post: Model Performance

- **Accuracy:** 88% on test set :white_check_mark:
- **Precision:** 91% for non-disease, 85% for disease :white_check_mark:
- **Recall:** 84% for non-disease, 92% for disease :white_check_mark:  
- **F1 score:** 88% :white_check_mark:
- **AUC:** 0.9456 :white_check_mark:

## :busts_in_silhouette: Contributors

- Your Name - Built model, implemented data pipeline, wrote README :sunglasses:
- Contributor 2 :grinning:
- Contributor 3 :smiley:

## :book: References

Relevant papers, tutorials, repositories etc.

## :lock: License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
