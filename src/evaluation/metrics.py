"""
Docstring for evaluation.metrics
"""

from sklearn.metrics import confusion_matrix, classification_report

def matrix_confusion(y_test,y_pred):
    return confusion_matrix(y_test,y_pred)

def report_classification(y_test,y_pred):
    return classification_report(y_test,y_pred)