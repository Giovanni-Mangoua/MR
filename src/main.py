"""
Docstring for main
"""
from data.load_data import load_dataset_set
from data.preprocess import preprocessing,encode_target,to_categorical,standardize
from models.classifier import Dense,ReLU,SGD
from models.train import model
from config import config
import pickle

#chemin d'acces au dataset
tr_ = "../dataset/trainset/Training_CKD_dataset.csv"

#train
data_tr = load_dataset_set(tr_)

preprocessing(data_tr)
encode_target(data_tr)

y_train = data_tr['Target'].values
y_train = y_train.reshape(y_train.shape[0],1)
X_train = data_tr.drop(['Target'],axis=1).values
X_train = standardize(X_train)

y_train = to_categorical(y_train, num_classes=5)

model.add(Dense(num_units=10))
model.add(ReLU())
model.add(Dense(num_units=10))
model.add(ReLU())
model.add(Dense(num_units=5)) 

model.optimizer = SGD(lr=config.LEARNING_RATE)

model.fit(X_train,y_train,batch_size=config.BATCH_SIZE,n_iter=config.EPOCHS)


#SAVE MODEL
pickle.dump(model,open('model.pkl','wb'))       