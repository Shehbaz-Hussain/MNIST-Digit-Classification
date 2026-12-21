# MNIST Handwritten Digit Classification

A PyTorch-based Artificial Neural Network (ANN) project for classifying handwritten digits (0–9) using the MNIST dataset.

This project implements a feedforward neural network, covering dataset loading, preprocessing, model training, validation, evaluation, visualization, and single-image inference.

## Project Overview

The MNIST dataset contains 70,000 grayscale images of handwritten digits. Each image has a resolution of 28 × 28 pixels.

The dataset is organized into:

- **Training dataset:** 60,000 images, split into 54,000 training and 6,000 validation samples.
- **Testing dataset:** 10,000 images.

The model learns to classify each image into one of ten digit classes (0–9).

## Technologies Used

- Python 3.13+
- PyTorch
- Torchvision
- NumPy
- Matplotlib

## Model Architecture

The project uses a feedforward Artificial Neural Network implemented with `torch.nn.Sequential`.

| Layer | Configuration |
|---|---|
| Input | 28 × 28 grayscale image |
| Flatten | Converts image into a 784-dimensional vector |
| Fully Connected | 128 neurons |
| Activation | ReLU |
| Output | 10 neurons (raw class logits) |

**Total trainable parameters:** 101,770

The output layer produces raw logits. PyTorch's `CrossEntropyLoss` internally applies the operations needed to calculate multiclass classification loss.

## Data Preprocessing

The preprocessing pipeline uses Torchvision transforms:

1. Load the MNIST dataset.
2. Convert images into PyTorch tensors using `ToTensor()`.
3. Normalize images using the MNIST mean (0.1307) and standard deviation (0.3081).
4. Split the original training dataset into training and validation subsets.
5. Load data in batches using PyTorch `DataLoader`.

## Model Training

| Configuration | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Cross Entropy Loss |
| Evaluation Metric | Accuracy |
| Epochs | 5 |
| Batch Size | 32 |
| Learning Rate | 0.001 |
| Random Seed | 42 |

The model is trained using backpropagation and gradient-based optimization. The checkpoint with the best validation accuracy is saved in `checkpoints/best_model.pth`.

## Experimental Results

The following results were obtained from the completed training and evaluation run:

| Metric | Result |
|---|---:|
| Final Training Accuracy | 98.63% |
| Best Validation Accuracy | 97.38% |
| Test Accuracy | 97.31% |
| Test Loss | 0.0882 |

The final test accuracy was measured using the independent 10,000-image MNIST test dataset.

## Training Visualization

Training and validation loss and accuracy curves are generated using Matplotlib.

**Graph location:** `outputs/graphs/training_results.png`
![Training Results](outputs/graphs/training_results.png)

## Project Structure

```text
MNIST-Digit-Classification/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── predict.py
│
├── checkpoints/
│   └── best_model.pth
│
├── outputs/
│   ├── graphs/
│   │   └── training_results.png
│   └── training_history.json
│
├── data/
│   └── MNIST/                 # Downloaded dataset (not tracked)
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

The `.venv/` directory contains the local Python virtual environment and is excluded from version control.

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

For a CPU-only Windows environment, install PyTorch and Torchvision using the official CPU package index:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```powershell
python -m pip install numpy matplotlib
```

Alternatively, install the listed dependencies using:

```bash
python -m pip install -r requirements.txt
```

### 5. Run the Complete Project

```bash
python main.py
```

The main program executes the following stages:

1. Model training.
2. Test dataset evaluation.
3. Training visualization.
4. Single-image digit prediction.

The MNIST dataset is downloaded automatically if it is not already available.

## Run Individual Modules

Each component can also be executed independently:

```bash
python -m src.train
python -m src.evaluate
python -m src.visualize
python -m src.predict
```

## Learning Outcomes

This project demonstrates practical implementation of:

- Artificial Neural Networks
- Supervised Learning
- Image Classification
- Dataset Loading and Preprocessing
- Tensor Normalization
- Forward Propagation
- Backpropagation
- Gradient-Based Optimization
- Model Validation and Evaluation
- Model Checkpointing
- Single-Image Inference
- Training Performance Visualization
- PyTorch Modular Project Development

## Author

**Shehbaz Hussain**

Artificial Intelligence Undergraduate Student

GitHub: [Shehbaz-Hussain](https://github.com/Shehbaz-Hussain)

---

*This project was developed as part of an Artificial Neural Networks academic assignment. It implements the equivalent classification workflow using PyTorch rather than the TensorFlow/Keras framework specified in the original assignment.*
