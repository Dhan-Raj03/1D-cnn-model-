# ECG Arrhythmia Detection using 1D CNN

This repository contains a machine learning project I built(its a vibe code project) . The goal was to take raw ECG (electrocardiogram) signals and classify them into 5 different heartbeat categories (Normal, Supraventricular, Ventricular, Fusion, and Unknown). 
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

### Confusion Matrix Analysis
<img width="559" height="592" alt="Screenshot 2026-12-07 111804" src="https://github.com/user-attachments/assets/62481e52-53cc-474c-9bcd-3579ef365bc2" />

Looking at the confusion matrix, we can see that the model performs exceptionally well on Class 0 (Normal) and Class 4, with near-perfect accuracy (1.00 and 0.99). 

However, the dataset is highly imbalanced. The model struggles a bit more with the minority classes. For example, it misclassifies 23% of Class 1 as Class 0, and 25% of Class 3 as Class 0. This tells me the model often defaults to predicting the majority class when it is unsure. In the future, I could fix this by using class weights or data augmentation for the minority classes.

### Training vs Validation Accuracy
<img width="419" height="315" alt="Screenshot 2026-12-07 111813" src="https://github.com/user-attachments/assets/1cc67b7a-99ea-4637-9c9c-fab5f29e20bc" />

This graph shows how the model learned over 15 epochs. 

The validation accuracy (orange line) jumps up significantly by epoch 2 and then stabilizes around 98.5%. The training accuracy (blue line) climbs steadily towards 99.5%. You can see a slight gap forming between the two lines towards the end. This indicates a small amount of overfitting, but the Dropout layer and Batch Normalization kept it from diverging completely. The model generalizes well to unseen data.
