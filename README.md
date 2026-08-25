# HorizonTechX_IrisFlowerClassification
# Iris Flower Classification

## Project Overview

This project is part of the **Horizon TechX Data Science Internship**. The objective is to build a machine learning classification model that can identify the species of an Iris flower based on its physical measurements.

The model uses the following four features:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

The target classes are:

* Iris-setosa
* Iris-versicolor
* Iris-virginica

## Dataset

The dataset used in this project is the **Iris Species Dataset** downloaded from Kaggle.

The dataset contains:

* 150 records
* 4 flower measurement features
* 1 target column
* 3 Iris species
* No missing values
* No duplicate records

### Dataset Columns

* `Id`
* `SepalLengthCm`
* `SepalWidthCm`
* `PetalLengthCm`
* `PetalWidthCm`
* `Species`

The `Id` column is used only as a record identifier and is excluded during model training.

## Project Workflow

The project follows a standard machine learning workflow:

1. Load the dataset
2. Understand the dataset structure
3. Check for missing values
4. Check duplicate records
5. Perform statistical analysis
6. Perform Exploratory Data Analysis
7. Visualize species distribution
8. Analyze relationships between features
9. Generate a correlation heatmap
10. Separate features and target
11. Split the dataset into training and testing sets
12. Train a Logistic Regression model
13. Generate predictions
14. Evaluate model performance
15. Generate a confusion matrix
16. Perform sample flower prediction

## Exploratory Data Analysis

EDA was performed to understand the characteristics and relationships present in the Iris dataset.

The dataset contains an equal number of samples for each species:

* Iris-setosa: 50
* Iris-versicolor: 50
* Iris-virginica: 50

This indicates that the dataset is balanced and does not have a major class imbalance problem.

The analysis also includes:

* Species distribution plot
* Pairplot
* Correlation heatmap
* Statistical summary

The visual analysis shows that petal-related features are particularly useful for differentiating between the flower species.

## Machine Learning Model

The classification algorithm used in this project is:

**Logistic Regression**

The dataset was divided into:

* 80% Training Data
* 20% Testing Data

This resulted in:

* Training Samples: 120
* Testing Samples: 30

A fixed `random_state` was used to ensure reproducible results.

## Model Performance

The Logistic Regression model achieved:

**Accuracy: 96.67%**

### Classification Report

| Species         | Precision | Recall | F1-Score |
| --------------- | --------: | -----: | -------: |
| Iris-setosa     |      1.00 |   1.00 |     1.00 |
| Iris-versicolor |      1.00 |   0.90 |     0.95 |
| Iris-virginica  |      0.91 |   1.00 |     0.95 |

Overall Accuracy: **0.97**

## Confusion Matrix

The confusion matrix obtained from the test dataset was:

```text
[[10  0  0]
 [ 0  9  1]
 [ 0  0 10]]
```

Interpretation:

* All 10 Iris-setosa samples were classified correctly.
* 9 out of 10 Iris-versicolor samples were classified correctly.
* 1 Iris-versicolor sample was predicted as Iris-virginica.
* All 10 Iris-virginica samples were classified correctly.

Overall, the model demonstrated strong classification performance.

## Technologies Used

* Python
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn
* VS Code

## Project Structure

```text
task1/
│
├── data/
│   └── Iris.csv
│
├── iris_classification.py
├── README.md
├── requirements.txt
└── .gitignore
```

The local Python virtual environment is excluded from the GitHub repository through `.gitignore`.

## Installation

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project directory:

```bash
cd HorizonTechX_IrisFlowerClassification
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run:

```bash
python iris_classification.py
```

The program will display:

* Dataset information
* Missing-value analysis
* Duplicate analysis
* Statistical summary
* EDA visualizations
* Training and testing sizes
* Model accuracy
* Classification report
* Confusion matrix
* Sample prediction

## Conclusion

The Iris Flower Classification project demonstrates a complete introductory machine learning workflow, including data preprocessing, exploratory analysis, visualization, model training, prediction, and evaluation.

The Logistic Regression classifier achieved an accuracy of **96.67%**, correctly classifying 29 out of 30 test samples.

The results demonstrate that Iris flower species can be effectively classified using sepal and petal measurements.

## Internship Task

**Horizon TechX — Data Science Internship**

**Task 1: Iris Flower Classification**
