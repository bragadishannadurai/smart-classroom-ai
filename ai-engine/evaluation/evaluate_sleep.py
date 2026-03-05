"""
Sleep Detection Evaluation
"""

# ===== IMPORTS =====
from typing import List
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_sleep_detection(
    true_states: List[str],
    predicted_states: List[str]
):
    """
    Evaluate sleep detection model
    """

    accuracy = accuracy_score(true_states, predicted_states)
    cm = confusion_matrix(true_states, predicted_states)

    print("\n========== SLEEP DETECTION ==========")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(true_states, predicted_states))

    return accuracy


# ===== TEST BLOCK =====
if __name__ == "__main__":
    true_states = ["Awake", "Drowsy", "Awake", "Drowsy", "Awake"]
    predicted_states = ["Awake", "Drowsy", "Drowsy", "Drowsy", "Awake"]

    evaluate_sleep_detection(true_states, predicted_states)