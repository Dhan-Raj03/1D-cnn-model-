# ECG Arrhythmia Detection using 1D CNN

This repository contains a machine learning project I built . The goal was to take raw ECG (electrocardiogram) signals and classify them into 5 different heartbeat categories (Normal, Supraventricular, Ventricular, Fusion, and Unknown). 
(its a vibe code project)
I used a 1D Convolutional Neural Network (CNN) because it is highly effective at finding patterns in time-series data like heartbeat signals.

## The Model Architecture
The model is built using TensorFlow and Keras. Instead of a standard 2D CNN used for images, this uses 1D layers to process the signal directly. 

Here is a breakdown of the architecture:
- Three 1D Convolutional layers (64, 128, and 256 filters) to extract features from the signal.
- I used the ELU (Exponential Linear Unit) activation function instead of ReLU. In my testing, it helped the model learn faster and avoid the "dying neuron" problem.
- Batch Normalization is applied after each layer to keep the training stable.
- MaxPooling1D is used to reduce the size of the data as it passes through the network.
- A Dense layer (2048 units) with a Dropout of 0.5. The Dropout was crucial here to stop the model from overfitting (memorizing the training data).
- The final layer uses Softmax to output the probability for each of the 5 classes.

## Results
The model reached a test accuracy of 98.50%. 

However, looking at the classification report, the dataset is highly imbalanced. The model is incredible at detecting Class 0 (Normal) and Class 4, but struggles slightly more with minority classes like Class 1 and Class 3. The macro-average F1 score is 0.90, which is a solid baseline for this specific dataset. 

## Dataset Setup (Important)
Because the dataset is around 450MB, I did not upload the CSV files to this repository. GitHub limits file sizes, and it is better practice to keep large data out of version control.
link for the date set is here (https://www.kaggle.com/datasets/protobioengineering/mit-bih-arrhythmia-database-modern-2023)

To run this code:
1. Download the MIT-BIH Arrhythmia Dataset from Kaggle: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
2. Extract the files so you have `mitbih_train.csv` and `mitbih_test.csv`.
3. Place both CSV files in the exact same folder as the `1D-model.ipynb` notebook.
4. Make sure you have the required libraries installed:
   pip install pandas numpy matplotlib scikit-learn tensorflow
5. Open the notebook and run all the cells. 

## What is in this repository?
- `1D-model.ipynb`: The main Jupyter Notebook containing the data preprocessing, model building, training loop, and evaluation (confusion matrix and classification report).
- `.gitignore`: Setup to prevent Python cache, datasets, and model weights from being uploaded.

# Result images 
<img width="419" height="315" alt="Screenshot 2026-12-07 111813" src="https://github.com/user-attachments/assets/6967cfb3-d153-4fe0-8882-509af8e6a3d5" />
<img width="419" height="315" alt="Screenshot 2026-12-07 111813" src="https://github.com/user-attachments/assets/278b284b-3f98-403d-976e-b1ffab3a3951" />

