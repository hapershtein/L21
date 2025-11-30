# Naive Bayes Classifier Project

This project contains two Python scripts that demonstrate the implementation of a Naive Bayes classifier for the Iris dataset.

## Scripts

1.  **`NaiveBayes.py`**: Implements a Gaussian Naive Bayes classifier from scratch using only the NumPy library for the core logic.
2.  **`NaiveBayesSkLearn.py`**: Implements the same classifier but utilizes the scikit-learn library for a more streamlined approach.

## How to Run the Scripts

1.  **Create a virtual environment:**
    ```bash
    python3 -m venv venv
    ```

2.  **Activate the virtual environment:**
    ```bash
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the scripts:**
    *   To run the from-scratch implementation:
        ```bash
        python3 NaiveBayes.py
        ```
    *   To run the scikit-learn implementation:
        ```bash
        python3 NaiveBayesSkLearn.py
        ```

## Results

Each script will:
- Print a data distribution analysis to the console.
- Display plots of the feature distributions and classification results.
- Generate a Markdown file (`Results.md` or `ResultsSkLearn.md`) with a summary of the results and the generated plots.
