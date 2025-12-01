import numpy as np
from collections import Counter

class Metrics:
    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        self.classes = np.unique(y_true)

    def accuracy(self):
        correct = np.sum(self.y_true == self.y_pred)
        return correct / len(self.y_true)

    def precision(self):
        precisions = []
        for cls in self.classes:
            tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
            fp = np.sum((self.y_true != cls) & (self.y_pred == cls))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            precisions.append(precision)
        return np.mean(precisions)

    def recall(self):
        recalls = []
        for cls in self.classes:
            tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
            fn = np.sum((self.y_true == cls) & (self.y_pred != cls))
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            recalls.append(recall)
        return np.mean(recalls)

    def f1_score(self, average='macro'):
        if average == 'macro':
            f1_scores = []
            for cls in self.classes:
                precision = self.precision_for_class(cls)
                recall = self.recall_for_class(cls)
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                f1_scores.append(f1)
            return np.mean(f1_scores)
        elif average == 'micro':
            tp = np.sum((self.y_true == self.y_pred) & (self.y_true == self.y_pred))
            fp = np.sum((self.y_true != self.y_pred) & (self.y_pred != self.y_true))
            fn = np.sum((self.y_true != self.y_pred) & (self.y_true == self.y_true))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    def precision_for_class(self, cls):
        tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
        fp = np.sum((self.y_true != cls) & (self.y_pred == cls))
        return tp / (tp + fp) if (tp + fp) > 0 else 0

    def recall_for_class(self, cls):
        tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
        fn = np.sum((self.y_true == cls) & (self.y_pred != cls))
        return tp / (tp + fn) if (tp + fn) > 0 else 0
