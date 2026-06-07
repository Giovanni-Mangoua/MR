"""
Docstring for data.preprocess
"""
import numpy as np

def preprocessing(df):
    df['Diabetes'] = df['Diabetes'].map({
        'Yes': 1,
        'No' : 0
    })
    df['Hypertension'] = df['Hypertension'].map({
        'Yes': 1,
        'No' : 0
    })
    df['Smoking_Status'] = df['Smoking_Status'].map({
        'Yes': 1,
        'No' : 0
    })
    df['Family_History_Kidney'] = df['Family_History_Kidney'].map({
        'Yes': 1,
        'No' : 0
    })

def encode_target(df):
    df['Target'] = df['Target'].map({
        'Healthy Kidney' : 0,
        'Kidney Failure (Stage 5)' : 1,
        'Mild CKD (Stage 1–2)' : 2,
        'Moderate CKD (Stage 3)' : 3,
        'Severe CKD (Stage 4)' : 4
    })


def decoded_target(pred):
    df = {
        0 : 'Healthy Kidney',
        1 : 'Kidney Failure (Stage 5)',
        2 : 'Mild CKD (Stage 1–2)',
        3 : 'Moderate CKD (Stage 3)',
        4 : 'Severe CKD (Stage 4)'
    }
    return df[pred]

#normalisation
def standardize(X):
    return (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

def to_categorical(y, num_classes=10):
    y_cal = np.zeros((y.shape[0], num_classes))
    for i, j in enumerate(y):
        y_cal[i,j] = 1
    return y_cal