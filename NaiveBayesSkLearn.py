import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

def main():
    # Load the Iris dataset
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)

    # Instantiate and train the Gaussian Naive Bayes model from scikit-learn
    nb_sklearn = GaussianNB()
    nb_sklearn.fit(X_train, y_train)

    with open('ResultsSkLearn.md', 'w') as f:
        f.write("# Naive Bayes Classifier Results (scikit-learn)\n\n")
        f.write("## Data Distribution Analysis (from training data)\n")
        print("Data Distribution Analysis (from training data):")
        
        # Calculate and write mean and variance for each class/feature from training data
        for class_idx, class_name in enumerate(target_names):
            X_c = X_train[y_train == class_idx]
            
            f.write(f"\n### Class: {class_name}\n")
            print(f"\nClass: {class_name}")

            # Prior probability (approximated from training set distribution)
            prior_prob = len(X_c) / len(X_train)
            f.write(f"- **Prior Probability:** {prior_prob:.2f}\n")
            print(f"  Prior Probability: {prior_prob:.2f}")

            for i, feature in enumerate(feature_names):
                mean = np.mean(X_c[:, i])
                variance = np.var(X_c[:, i])
                
                f.write(f"- **Feature: {feature}**\n")
                f.write(f"  - **Mean:** {mean:.2f}\n")
                f.write(f"  - **Variance:** {variance:.2f}\n")
                print(f"  Feature: {feature}")
                print(f"    Mean: {mean:.2f}")
                print(f"    Variance: {variance:.2f}")

        # Plot histograms (using the full dataset for representative distributions)
        plt.figure(figsize=(12, 8))
        for i in range(X.shape[1]):
            plt.subplot(2, 2, i + 1)
            for c in np.unique(y):
                sns.histplot(X[y == c, i], kde=True, label=target_names[c])
            plt.title(f'Histogram of {feature_names[i]}')
            plt.xlabel('Value')
            plt.ylabel('Frequency')
            plt.legend()
        plt.suptitle('Feature Distribution by Class (scikit-learn)', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig('feature_histograms_sklearn.png')
        plt.show()

        # --- Classification and Evaluation ---
        predictions = nb_sklearn.predict(X_test)
        acc = accuracy_score(y_test, predictions)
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
            # Find the predicted class for this misclassified point
            # This is a bit more complex for plotting as we want to show original vs predicted
            # For simplicity in this plot, we just mark them as misclassified
            # A confusion matrix would be better for detailed error analysis
            plt.scatter(
                misclassified[misclassified_true_labels == c, 0],
                misclassified[misclassified_true_labels == c, 1],
                marker='x',
                s=100,
                c='red',
                label=f'Misclassified - Was {target_names[c]}'
            )
        
        plt.title('Naive Bayes Classification on Iris Dataset (scikit-learn)')
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.legend()
        plt.savefig('classification_results_sklearn.png')
        plt.show()

        f.write("\n## Visualizations\n")
        f.write("![Feature Histograms](feature_histograms_sklearn.png)\n")
        f.write("![Classification Results](classification_results_sklearn.png)\n")

if __name__ == '__main__':
    main()
