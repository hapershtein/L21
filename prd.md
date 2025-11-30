# Product Requirements Document: Naive Bayes Classifier Project

## 1. Overview

This document outlines the product requirements for a project that demonstrates the implementation of a Naive Bayes classifier. The primary goal is to showcase the algorithm's functionality, both from a foundational level (from-scratch implementation) and using a standard machine learning library (scikit-learn).

## 2. Goals and Objectives

- **Functional Goal:** To correctly classify the Iris dataset species using a Gaussian Naive Bayes algorithm.
- **Educational Goal:** To provide a clear comparison between a from-scratch implementation and a library-based implementation, highlighting the underlying mathematics and the convenience of high-level libraries.
- **Performance Goal:** To achieve high classification accuracy on the test set.

## 3. Features

### 3.1. From-Scratch Classifier (`NaiveBayes.py`)

- **Data Loading:** Loads the Iris dataset.
- **Manual Implementation:** Implements the Gaussian Naive Bayes algorithm using NumPy.
- **Model Training:** Calculates class priors, and the mean and variance for each feature per class.
- **Prediction:** Classifies new data points based on the trained model.
- **Analysis:** Outputs data distribution metrics (mean, variance, priors).
- **Visualization:** Generates and displays histograms for feature distributions and a scatter plot for classification results.
- **Reporting:** Saves all analysis and visualizations into a `Results.md` file.

### 3.2. Scikit-learn Classifier (`NaiveBayesSkLearn.py`)

- **Data Loading:** Loads the Iris dataset.
- **Library Implementation:** Utilizes the `sklearn.naive_bayes.GaussianNB` class.
- **Standard ML Workflow:** Uses `train_test_split`, `fit`, and `predict` from scikit-learn.
- **Evaluation:** Calculates accuracy using `sklearn.metrics.accuracy_score`.
- **Visualization:** Generates and displays plots identical in format to the from-scratch version for direct comparison.
- **Reporting:** Saves all analysis and visualizations into a `ResultsSkLearn.md` file.

## 4. Technical Requirements

- **Language:** Python 3
- **Libraries:**
    - `numpy`: For numerical operations in the from-scratch implementation.
    - `scikit-learn`: For the library-based implementation and data handling.
    - `matplotlib` & `seaborn`: For data visualization.
- **Environment:** The project must be runnable in a virtual environment with dependencies listed in `requirements.txt`.

## 5. Success Metrics

- The accuracy of both models should be high (typically >90% for the Iris dataset with Naive Bayes).
- The output reports (`Results.md` and `ResultsSkLearn.md`) are generated correctly and are easily understandable.
- The code is well-structured and follows basic Python conventions.
