"""
Docstring for models.classifier
"""
import numpy as np
from matplotlib import pyplot as plt

#Couche Relu
class ReLU:
    
    def __init__ (self):
        self.mask = None
        
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d_out):
        return d_out * self.mask

#Couche Dense
class Dense:
    def __init__(self, num_units):
        self.num_units = num_units
        self.W = None
        self.b = None
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        if self.W is None:
            self.W = 2 * np.random.randn(x.shape[1],self.num_units).astype('float32') * 0.01
            self.b = np.random.randn(1,self.num_units).astype('float32') * 0.01
        return np.dot(x,self.W) + self.b

    def backward(self, d_out): 
        self.dW = self.x.T.dot(d_out)
        self.db = np.sum(d_out, axis=0)
        return d_out.dot(self.W.T)

#Optimizer SGD (Stcohastic Gradient Descent)   
class SGD:
    def __init__(self, lr=0.001):
        self.lr = lr

    def step(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g

#Modele Classification multi-classe
class Sequential:
    
    def __init__(self):
        self.model = []
        self.optimizer = None
        self.X = None
        self.y = None
        
    #fonction softmax
    def softmax(self,x):
        exp_x = np.exp(x - np.max(x,axis=1,keepdims=True))
        return exp_x / np.sum(exp_x,axis=1,keepdims=True)

    #entropie croisee categorielle
    def categorical_cross_entropy(self,A,y):
        m = y.shape[0]
        loss = -np.sum(y * np.log(A + 1e-15)) / m  
        return loss

    def grad_softmax(self,pred, y):
        return (pred - y) / len(y)
        
    def get_batches(self,X, y, batch_size):
        N = X.shape[0]
        idx = np.random.permutation(N)

        for i in range(0, N, batch_size):
            batch_idx = idx[i:i+batch_size]
            yield X[batch_idx], y[batch_idx]
            
    def add(self,m):
        self.model.append(m)
        
    def predict(self,X, y):
        out = X
        for layer in self.model:
            out = layer.forward(out)
        A = self.softmax(out)
        pred = np.argmax(A, axis=1)
        labels = np.argmax(y, axis=1)
        prob = np.mean(pred == labels)
        return prob, pred
    
    def give_class(self,X):
        out = X
        for layer in self.model:
            out = layer.forward(out)
        A = self.softmax(out)
        pred = np.argmax(A, axis=1)
        return pred  
        
    def fit(self,X, y, batch_size=32, n_iter=100):
        
        self.X = X
        self.y = y
        
        losses = []
        acc = []
        
        for epoch in range(n_iter):
            l = 0
            a = 0
            cmpt = 0
            for Xb, yb in self.get_batches(X,y,batch_size):
                out = Xb
                for layer in self.model:
                    out = layer.forward(out)

                probs = self.softmax(out)
                loss = self.categorical_cross_entropy(probs, yb)
                
                l += loss
                score,_ = self.predict(Xb,yb)
                a += score
                cmpt += 1

                grad = self.grad_softmax(probs, yb)
                for layer in reversed(self.model):
                    grad = layer.backward(grad)

                params, grads = [], []
                for layer in self.model:
                    if hasattr(layer, "W"):
                        params += [layer.W, layer.b]
                        grads += [layer.dW, layer.db]
                    if hasattr(layer, "weights"):
                        params += [layer.weights, layer.bias]
                        grads += [layer.dW, layer.db]

                self.optimizer.step(params, grads)
                
            losses.append(l/cmpt)
            acc.append(a/cmpt)

            print(f"Epoch {epoch+1}")
            
        plt.figure(figsize=(12,8))
        plt.subplot(1,2,1)
        plt.plot(losses, label='Loss Train')
        plt.legend()
        plt.subplot(1,2,2)
        plt.plot(acc, label='Acc Train')
        plt.legend()
        plt.show()