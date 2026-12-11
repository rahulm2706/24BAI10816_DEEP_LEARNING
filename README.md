# Artificial Neural Network (ANN) Lab Experiments

Implementation and empirical evaluation of Artificial Neural Networks across classification, regression, and hyperparameter tuning tasks using TensorFlow/Keras on Kaggle.

## Experiments Overview

| Exp | Title | Dataset | Task Type | Key Concepts |
| :--- | :--- | :--- | :--- | :--- |
| **1** | [Handwritten Digit Recognition](./Experiment_1_MNIST_Digit_Recognition_ANN.ipynb) | MNIST (70,000 images) | Multiclass Classification | Dense layers, ReLU, Softmax, Backpropagation, 60:40 / 70:30 / 80:20 Splits |
| **2** | [Email / SMS Spam Classification](./Experiment_2_Spam_Classification_ANN.ipynb) | SMS Spam Collection | Binary Classification | TF-IDF Vectorization, Sigmoid Activation, Binary Cross-Entropy, Split Comparison |
| **3** | [House Price Prediction](./Experiment_3_House_Price_Prediction_ANN.ipynb) | California Housing | Regression + Tier Classification | StandardScaler, Linear Output, MSE, Adam, MAE/RMSE, Price-Tier Confusion Matrix |
| **4** | [Multiclass Flower Classification](./Experiment_4_Iris_Flower_Classification_ANN.ipynb) | Iris Dataset | Multiclass Classification | One-Hot Encoding, Softmax, Categorical Cross-Entropy, Split Comparison |
| **5** | [Effect of Hidden Layers & Hyperparameters](./Experiment_5_Hyperparameter_Tuning_ANN.ipynb) | Breast Cancer Wisconsin | Architecture & Tuning Study | Layer Depth, Neuron Count, Learning Rate, Batch Size, Dropout, Overfitting vs. Underfitting |

## Key Visual Results

### Experiment 1: MNIST Split Comparison Confusion Matrices
![Experiment 1 Confusion Matrices](images/exp1_splits_confusion_matrices.png)

### Experiment 5: Learning Curves (Underfitting vs. Optimal vs. Overfitting)
![Experiment 5 Learning Curves](images/exp5_learning_curves_comparison.png)
