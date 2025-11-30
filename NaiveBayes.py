import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from collections import Counter

class NaiveBayes:
    """
    A Gaussian Naive Bayes classifier implemented from scratch using NumPy.
    """
    def fit(self, X, y):
        """
        Train the Naive Bayes model.

        Args:
            X (np.ndarray): Training data, shape (n_samples, n_features).
            y (np.ndarray): Target values, shape (n_samples,).
        """
        n_samples, n_features = X.shape
        self._classes = np.unique(y)
        n_classes = len(self._classes)

        # Calculate mean, variance, and prior for each class
        self._mean = np.zeros((n_classes, n_features), dtype=np.float64)
        self._var = np.zeros((n_classes, n_features), dtype=np.float64)
        self._priors = np.zeros(n_classes, dtype=np.float64)

        for idx, c in enumerate(self._classes):
            X_c = X[y == c]
            self._mean[idx, :] = X_c.mean(axis=0)
            self._var[idx, :] = X_c.var(axis=0)
            self._priors[idx] = X_c.shape[0] / float(n_samples)

    def _pdf(self, class_idx, x):
        """
        Calculate the probability density function for a given data point.

        Args:
            class_idx (int): The index of the class.
            x (np.ndarray): A single data point.

        Returns:
            np.ndarray: The probability density for each feature.
        """
        mean = self._mean[class_idx]
        var = self._var[class_idx]
        numerator = np.exp(-((x - mean) ** 2) / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator

    def predict(self, X):
        """
        Predict the class labels for a given set of data points.

        Args:
            X (np.ndarray): The data to classify.

        Returns:
            np.ndarray: The predicted class labels.
        """
        y_pred = [self._predict(x) for x in X]
        return np.array(y_pred)

    def _predict(self, x):
        """
        Predict the class label for a single data point.

        Args:
            x (np.ndarray): A single data point.

        Returns:
            int: The predicted class label.
        """
        posteriors = []

        # Calculate posterior probability for each class
        for idx, c in enumerate(self._classes):
            prior = np.log(self._priors[idx])
            class_conditional = np.sum(np.log(self._pdf(idx, x)))
            posterior = prior + class_conditional
            posteriors.append(posterior)

        # Return class with the highest posterior probability
        return self._classes[np.argmax(posteriors)]


def train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Simple train-test split implementation.
    """
    np.random.seed(random_state)
    n_samples = X.shape[0]
    test_indices = np.random.choice(n_samples, int(n_samples * test_size), replace=False)
    train_indices = np.array(list(set(range(n_samples)) - set(test_indices)))
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    return X_train, X_test, y_train, y_test

def accuracy(y_true, y_pred):
    """
    Calculate the accuracy of the predictions.
    """
    return np.sum(y_true == y_pred) / len(y_true)

def main():
    # Load the Iris dataset
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)

    # Instantiate and train the Naive Bayes model
    nb = NaiveBayes()
    nb.fit(X_train, y_train)

    with open('Results.md', 'w') as f:
        f.write("# Naive Bayes Classifier Results\n\n")
        f.write("## Data Distribution Analysis\n")
        # --- Data Analysis and Visualization ---
        print("Data Distribution Analysis:")
        for idx, c in enumerate(nb._classes):
            class_name = target_names[c]
            print(f"\nClass: {class_name}")
            f.write(f"\n### Class: {class_name}\n")
            
            prior_prob = nb._priors[idx]
            print(f"  Prior Probability: {prior_prob:.2f}")
            f.write(f"- **Prior Probability:** {prior_prob:.2f}\n")

            for i, feature in enumerate(feature_names):
                mean = nb._mean[idx, i]
                variance = nb._var[idx, i]
                print(f"  Feature: {feature}")
                print(f"    Mean: {mean:.2f}")
                print(f"    Variance: {variance:.2f}")
                f.write(f"- **Feature: {feature}**\n")
                f.write(f"  - **Mean:** {mean:.2f}\n")
                f.write(f"  - **Variance:** {variance:.2f}\n")


        # Plot histograms
        plt.figure(figsize=(12, 8))
        for i in range(X.shape[1]):
            plt.subplot(2, 2, i + 1)
            for c in np.unique(y):
                sns.histplot(X[y == c, i], kde=True, label=target_names[c])
            plt.title(f'Histogram of {feature_names[i]}')
            plt.xlabel('Value')
            plt.ylabel('Frequency')
            plt.legend()
        plt.suptitle('Feature Distribution by Class', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig('feature_histograms.png')
        plt.show()

        # --- Classification and Evaluation ---
        predictions = nb.predict(X_test)
        acc = accuracy(y_test, predictions)
        print(f"\nAccuracy on test set: {acc:.2f}")
        f.write("\n## Classification Results\n")
        f.write(f"**Accuracy on test set:** {acc:.2f}\n")


        # Visualize classification results
        # We will use the first two features for visualization
        plt.figure(figsize=(10, 6))
        
        # Plot correctly classified points
        correctly_classified = X_test[predictions == y_test]
        correct_labels = y_test[predictions == y_test]
        
        for c in np.unique(correct_labels):
            plt.scatter(
                correctly_classified[correct_labels == c, 0],
                correctly_classified[correct_labels == c, 1],
                label=f'Correct - {target_names[c]}',
                alpha=0.7
            )

        # Plot misclassified points
        misclassified = X_test[predictions != y_test]
        misclassified_true_labels = y_test[predictions != y_test]
        
        for c in np.unique(misclassified_true_labels):
            plt.scatter(
                misclassified[misclassified_true_labels == c, 0],
                misclassified[misclassified_true_labels == c, 1],
                marker='x',
                s=100,
                c='red',
                label=f'Misclassified - Was {target_names[c]}'
            )
        
        plt.title('Naive Bayes Classification on Iris Dataset')
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.legend()
        plt.savefig('classification_results.png')
        plt.show()

        f.write("\n## Visualizations\n")
        f.write("![Feature Histograms](feature_histograms.png)\n")
        f.write("![Classification Results](classification_results.png)\n")

if __name__ == '__main__':
    main()
