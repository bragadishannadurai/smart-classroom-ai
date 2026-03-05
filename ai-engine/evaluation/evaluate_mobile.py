"""
Mobile Detection Evaluation
"""

# ===== IMPORTS =====
from typing import List
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix


def evaluate_mobile_detection(
    true_labels: List[int],
    predicted_labels: List[int]
):
    """
    Binary evaluation for phone detection
    """

    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    cm = confusion_matrix(true_labels, predicted_labels)

    print("\n========== MOBILE DETECTION ==========")
    print(f"Accuracy : {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall   : {recall:.2%}")
    print("\nConfusion Matrix:")
    print(cm)

    return accuracy, precision, recall


# ===== TEST BLOCK =====
if __name__ == "__main__":
    true_labels = [1, 0, 1, 1, 0, 0, 1]
    predicted_labels = [1, 0, 0, 1, 0, 1, 1]

    evaluate_mobile_detection(true_labels, predicted_labels)