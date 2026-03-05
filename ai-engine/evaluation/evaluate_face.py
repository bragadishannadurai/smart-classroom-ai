"""
Face Recognition Evaluation
"""

# ===== IMPORTS =====
from typing import List
from sklearn.metrics import accuracy_score, classification_report


def evaluate_face_recognition(
    true_labels: List[str],
    predicted_labels: List[str]
):
    """
    Evaluate face recognition performance
    """

    accuracy = accuracy_score(true_labels, predicted_labels)

    print("\n========== FACE RECOGNITION ==========")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(true_labels, predicted_labels))

    return accuracy


# ===== TEST BLOCK =====
if __name__ == "__main__":
    true_labels = ["S001", "S002", "S003", "S001"]
    predicted_labels = ["S001", "S002", "Unknown", "S001"]

    evaluate_face_recognition(true_labels, predicted_labels)