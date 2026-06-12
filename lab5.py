import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
sns.set()


# Initializations
X = np.array([3.5,0.35,3.2,-2.0,1.5,-0.5])
Y = np.array([0.5,0.5,0.5,0.5,0.1,0.3])

w_init = 2
b_init = 1

def sigmoid(a):
  return 1/(1+np.exp(-a))

for x in X:
  a_11 = w_init*x+b_init
  h_11 = sigmoid(a_11)
  print(h_11)



# errors
for x, y in zip(X,Y):
  a_11 = w_init*x + b_init
  h_11 = sigmoid(a_11)
  err = (h_11-y)
  print(err)


  # squared errors
for x, y in zip(X,Y):
  a_11 = w_init*x + b_init
  h_11 = sigmoid(a_11)
  err = (h_11-y)**2
  print(err)

# Accumation of error
err = 0
for x, y in zip(X,Y):
  a_11 = w_init*x + b_init
  h_11 = sigmoid(a_11)
  err += (h_11-y)**2
print(err)



def grad_w(x,y,w,b):
  a_11 = w*x+b
  y_hat = sigmoid(a_11)
  grad = -2*(y-y_hat)*y_hat*(1-y_hat)*x
  return grad

for x,y in zip(X,Y):
  gw = grad_w(x,y,w=2,b=1)
  print("weight gradients: ")
  print(gw)


def grad_b(x,y,w,b):
  a_11 = w*x+b
  y_hat = sigmoid(a_11)
  grad = -2*(y-y_hat)*y_hat*(1-y_hat)
  return grad

for x,y in zip(X,Y):
  gb = grad_b(x,y,w=2,b=1)
  print("bias gradients:")
  print(gb)


x = 3.5
w= 2
b= 1
a_11 = w*x+b
y_hat = sigmoid(a_11)
print(y_hat)



y = 0.5
err = (y - y_hat)**2
print(err)


#updates
eta = 0.9
print("grad w = ", grad_w(x=3.5, y=0.5, w=2, b=1))
print("grad b = ", grad_b(x=3.5, y=0.5, w=2, b=1))

w_new = w - eta*grad_w(x=3.5, y=0.5, w=2, b=1)
b_new = b - eta*grad_b(x=3.5, y=0.5, w=2, b=1)

print("w_new = ", w_new)
print("b_new = ", b_new)



# for entire dataset
w =2
b=1
eta = 0.9
for (x,y) in zip(X,Y):
  dw = grad_w(x, y, w=w, b=b)
  db = grad_b(x, y, w=w, b=b)
  w = w - eta * dw
  b = b - eta * db


print(w, "\t", b)



w =2
b=1
eta = 0.9
epochs = 10
J = []
for i in range(epochs):
  err = 0
  for (x,y) in zip(X,Y):
    dw = grad_w(x, y, w=w, b=b)
    db = grad_b(x, y, w=w, b=b)
    w = w - eta * dw
    b = b - eta * db
    err += (y-sigmoid(w*x+b))**2
  J.append([w.round(4),b.round(4),(err/X.shape[0]).round(4)])



journal = pd.DataFrame(J,columns=["w","b","Loss"])
journal.index.name = "epochs"
journal



X = np.array([3.5,0.35,3.2,-2.0,1.5,-0.5])
Y = np.array([0.5,0.5,0.5,0.5,0.1,0.3])

def sigmoid(a):
  return 1/(1+np.exp(-a))

def grad_w(x,y,w,b):
  a_11 = w*x+b
  y_hat = sigmoid(a_11)
  grad = -2*(y-y_hat)*y_hat*(1-y_hat)*x
  return grad

def grad_b(x,y,w,b):
  a_11 = w*x+b
  y_hat = sigmoid(a_11)
  grad = -2*(y-y_hat)*y_hat*(1-y_hat)
  return grad

# for batch gradient descent
w = 2
b = 1
eta = 0.9
epochs = 10
J = []
for i in range(epochs):
    dw_total = 0
    db_total = 0
    err = 0
    for (x, y) in zip(X, Y):
        dw_total += grad_w(x, y, w=w, b=b)
        db_total += grad_b(x, y, w=w, b=b)
        err += (y - sigmoid(w*x + b))**2
    # Average gradients
    dw_avg = dw_total / X.shape[0]
    db_avg = db_total / X.shape[0]
    # Single update per epoch
    w = w - eta * dw_avg
    b = b - eta * db_avg
    J.append([
        round(w,4),
        round(b,4),
        round(err/X.shape[0],4)
    ])

journalbatch = pd.DataFrame(J,columns=["w","b","Loss"])
journalbatch.index.name = "epochs"
journalbatch



X = np.array([3.5,0.35,3.2,-2.0,1.5,-0.5])
Y = np.array([0.5,0.5,0.5,0.5,0.1,0.3])

def sigmoid(a):
  return 1/(1+np.exp(-a))

def grad_w(x,y,w,b):
  a_11 = w*x+b
  y_hat = sigmoid(a_11)
  grad = -2*(y-y_hat)*y_hat*(1-y_hat)*x
  return grad

def grad_b(x,y,w,b):
  a_11 = w*x+b
  y_hat = sigmoid(a_11)
  grad = -2*(y-y_hat)*y_hat*(1-y_hat)
  return grad

# for mini-batch gradient descent
w = 2
b = 1
eta = 0.9
epochs = 10
batch_size = 3
for epoch in range(epochs):
    err = 0
    for start in range(0, len(X), batch_size):
        X_batch = X[start:start+batch_size]
        Y_batch = Y[start:start+batch_size]
        dw_total = 0
        db_total = 0
        for x, y in zip(X_batch, Y_batch):
            dw_total += grad_w(x, y, w=w, b=b)
            db_total += grad_b(x, y, w=w, b=b)
            err += (y - sigmoid(w*x+b))**2
        # Average gradients of current batch
        dw_avg = dw_total / len(X_batch)
        db_avg = db_total / len(X_batch)
        # Update after batch
        w = w - eta * dw_avg
        b = b - eta * db_avg
    J.append([
        round(w,4),
        round(b,4),
        round(err/X.shape[0],4)
    ])

journalbatch = pd.DataFrame(J,columns=["w","b","Loss"])
journalbatch.index.name = "epochs"
journalbatch