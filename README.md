# MNIST Handwritten Digit Classification

A deep learning project that classifies handwritten digits (0-9) using the MNIST dataset and a feedforward neural network built with TensorFlow and Keras.

## Project Overview

The MNIST dataset contains 70,000 grayscale images of handwritten digits. Each image has a resolution of 28 x 28 pixels.

This project implements an Artificial Neural Network (ANN) to recognize handwritten digits through supervised learning.

The dataset is divided into:
- **Training set:** 60,000 images
- **Testing set:** 10,000 images

## Technologies Used

- Python 3.13+
- TensorFlow
- Keras
- NumPy
- Matplotlib

## Model Architecture

The model uses a Sequential neural network with the following layers:

| Layer | Configuration |
|---|---|
| Input | 28 x 28 pixels |
| Flatten | Converts the image into a 1D vector |
| Dense | 128 neurons, ReLU activation |
| Output | 10 neurons, Softmax activation |

**Total trainable parameters:** 101,770

## Data Preprocessing

The following preprocessing steps are performed:

1. Load the MNIST dataset using Keras.
2. Separate training and testing datasets.
3. Normalize pixel values from the range 0-255 to 0–1.
4. Use integer labels representing digits from 0 to 9.

## Model Training

The model is compiled using:

- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Evaluation Metric:** Accuracy
- **Epochs:** 5
- **Batch Size:** 32
- **Validation Split:** 10%

## Results

The model achieved the following results during the recorded execution:

| Metric | Result |
|---|---:|
| Training Accuracy | 98.74% |
| Validation Accuracy | 97.52% |
| Test Accuracy | 97.32% |
| Test Loss | 0.0898 |

The training and validation accuracy/loss curves are saved in `training_results.png`.

## Project Structure

```text
MNIST-Digit-Classification/
|
|-- main.py
|-- requirements.txt
|-- README.md
|-- training_results.png
|-- .gitignore
|-- .vscode/
```
The `.venv/` directory contains the local virtual environment and should not be included in version control or the submission ZIP.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Shehbaz-Hussain/MNIST-Digit-Classification.git
cd MNIST-Digit-Classification
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the Project

```bash
python main.py
```

The program downloads the MNIST dataset if it is not already available, trains the neural network, evaluates its performance, and generates the training visualization.

## Output

After successful execution, the project generates:

- Training and validation accuracy measurements.
- Training and validation loss measurements.
- Final test accuracy and loss.
- `training_results.png` containing the learning curves.

## Learning Outcomes

This project demonstrates practical implementation of:

- Artificial Neural Networks
- Supervised Learning
- Image Classification
- Neural Network Architecture
- Data Normalization
- Model Training and Evaluation
- TensorFlow and Keras

## Author

**Shehbaz Hussain**

AI Undergraduate Student

GitHub: [Shehbaz-Hussain](https://github.com/Shehbaz-Hussain)

---

*This project was developed as part of an Artificial Neural Networks academic assignment.*