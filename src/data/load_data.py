"""
Docstring for data.load_data
"""

import pandas as pd

#load training or test set
def load_dataset_set(tr_):
    return pd.read_csv(tr_)
