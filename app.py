from src.data.load_data import load_dataset_set
from src.data.preprocess import preprocessing,encode_target,to_categorical,standardize,decoded_target
from src.evaluation.metrics import matrix_confusion,report_classification
import pickle

model = pickle.load(open('src/model.pkl','rb'))

ts_ = "dataset/testset/Testing_CKD_dataset.csv"

data_ts = load_dataset_set(ts_)

preprocessing(data_ts)
encode_target(data_ts)

y_test = data_ts['Target'].values
Y_test = y_test.reshape(y_test.shape[0],1)
X_test = data_ts.drop(['Target'],axis=1).values
X_test = standardize(X_test)

y_test = to_categorical(Y_test, num_classes=5)

score , pred = model.predict(X_test,y_test)

print("Performance du modele")
print(score)
print("Matrix Confusion")
print(matrix_confusion(Y_test,pred))
print("Classification report")
print(report_classification(Y_test,pred))
"""

data = []
data.append(12)

X_test = np.array([data])
X_test = preprocessing(X_test)
X_test = standardize(X_test)

y_pred = model.give_class(X_test)

decoded_target(y_pred) 
"""