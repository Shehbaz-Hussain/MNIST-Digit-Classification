
"""
MNIST Handwritten Digit Classification
Artificial Neural Networks - Assignment 1

Central entry point for the PyTorch implementation.
"""

from src.train import main as train_model
from src.evaluate import main as evaluate_model
from src.visualize import plot_training_history
from src.predict import main as predict_digit


def main():

    print("\n" + "=" * 55)
    print("MNIST HANDWRITTEN DIGIT CLASSIFICATION")
    print("PyTorch Implementation")
    print("=" * 55)

    # Step 1: Train the neural network.
    print("\n[1/4] TRAINING MODEL")
    train_model()

    # Step 2: Evaluate the trained model.
    print("\n[2/4] EVALUATING MODEL")
    evaluate_model()

    # Step 3: Generate training graphs.
    print("\n[3/4] GENERATING TRAINING VISUALIZATIONS")
    plot_training_history()

    # Step 4: Predict a handwritten digit.
    print("\n[4/4] RUNNING SAMPLE PREDICTION")
    predict_digit()

    print("\n" + "=" * 55)
    print("COMPLETE MNIST WORKFLOW FINISHED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()
