# Simple Linear Regression for Salary Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/NumPy-Used-informational?style=for-the-badge&logo=numpy" />
  <img src="https://img.shields.io/badge/Pandas-Used-informational?style=for-the-badge&logo=pandas" />
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-orange?style=for-the-badge&logo=plotly" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Linear%20Regression-f7931e?style=for-the-badge&logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge" />
</p>

<p align="center">
  A beginner-friendly machine learning project that applies <b>Simple Linear Regression</b> to predict salary based on years of experience.
</p>

---

## Overview

This project demonstrates the implementation of **Simple Linear Regression** using Python and the well-known `Salary_Data.csv` dataset.

The model learns the relationship between:

- **Years of Experience** → Independent Variable
- **Salary** → Dependent Variable

After training, the model predicts salary values and visualizes the regression line on both the training set and the test set.

---

## Dataset

The dataset used in this project is:

- `Salary_Data.csv`

It includes two columns:

| Column Name       | Description           |
| ----------------- | --------------------- |
| `YearsExperience` | Input feature (`X`)   |
| `Salary`          | Target variable (`y`) |

This dataset is commonly used for learning the basics of regression in machine learning.

---

## Tech Stack

- **Python**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **Scikit-learn**

---

## Installation

Clone the repository and install the required dependencies:
```bash
git clone https://github.com/your-username/simple-linear-regression.git
cd simple-linear-regression
pip install numpy pandas matplotlib scikit-learn

---

## Project Structure

bash
simple-linear-regression/
│
├── Salary_Data.csv
├── simple_linear_regression.py
├── README.md
└── images/
├── training_set_result.png
└── test_set_result.png

---

## Code

python
# Importing Libraries

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing Dataset

dataset = pd.read_csv('Salary_Data.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# Splitting Dataset Into Training_Set AND Test_Set

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

# Training The Simple Linear Regression Model On The Training Set.

from sklearn.linear_model import LinearRegression

regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Predicting Model On Test_Set

y_prediction = regressor.predict(X_test)

# Visualizing The Training_Set

plt.scatter(X_train, y_train, color = 'red')
plt.plot(X_train, regressor.predict(X_train), color = 'blue')
plt.title('Salary vs Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

# Visualizing The Test_Set

plt.scatter(X_test, y_test, color = 'red')
plt.plot(X_train, regressor.predict(X_train), color = 'blue')
plt.title('Salary vs Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

---

## Workflow

The project follows these steps:

1. **Import the necessary libraries**
2. **Load the dataset**
3. **Separate features and target**
4. **Split the dataset into training and test sets**
5. **Train the linear regression model**
6. **Predict salaries for the test set**
7. **Visualize the regression results**

---

## Visual Results

### Training Set
<p align="center">
  <img src="images/training_set_result.png" alt="Training Set Result" width="700"/>
</p>

### Test Set
<p align="center">
  <img src="images/test_set_result.png" alt="Test Set Result" width="700"/>
</p>

> Replace the image files above with your actual project screenshots.

---

## What This Project Shows

- How to use **Simple Linear Regression**
- How to train a model using **scikit-learn**
- How to split data into **training** and **test** sets
- How to visualize regression results using **Matplotlib**
- How salary changes with increasing years of experience

---

## Expected Insight

The model reveals a **positive linear relationship** between:

- **Years of Experience**
- **Salary**

This means that, in general, salary tends to increase as years of experience increase.

---

## Use Cases

This simple project can help beginners understand:

- the basics of supervised learning
- regression modeling
- data preprocessing
- model training and prediction
- result visualization

---

## Requirements

If you want, you can also create a `requirements.txt` file with the following content:

txt
numpy
pandas
matplotlib
scikit-learn

Then install everything with:

bash
pip install -r requirements.txt

---

## Future Improvements

Possible enhancements for this project:

- Add evaluation metrics such as:
  - MAE
  - MSE
  - RMSE
  - R² Score
- Save the trained model
- Build a small web app for salary prediction
- Improve plot styling
- Add user input for custom prediction

---

## Author

This project was created as a practical introduction to **Simple Linear Regression** using Python.

If you found this project helpful, feel free to ⭐ the repository.

---
