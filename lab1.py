import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


X = np.array([3.5,0.35,3.5,-2.0,1.5,-0.7])
w_init = -1
b_init = 2
def sigmoid(a):
  return 1 / (1+np.exp(-a))


import numpy as np

X = np.array([3.5, 0.35, 3.5, -2.0, 1.5, -0.7])

w_init = -1
b_init = 2

def binary_step(x):
    return np.where(x >= 0, 1, 0)

def linear(x):
    return x

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def prelu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

def selu(x):
    alpha = 1.67326324
    scale = 1.05070098
    return scale * np.where(x > 0, x, alpha * (np.exp(x) - 1))

def softplus(x):
    return np.log1p(np.exp(x))

def softsign(x):
    return x / (1 + np.abs(x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

z = w_init * X + b_init

print("z =", z)

print("Binary Step :", binary_step(z))
print("Linear:", linear(z))
print("Sigmoid:", sigmoid(z))
print("Tanh:", tanh(z))
print("ReLU:", relu(z))
print("Leaky ReLU:", leaky_relu(z))
print("PReLU:", prelu(z))
print("ELU:", elu(z))
print("SELU:", selu(z))
print("Softplus:", softplus(z))
print("Softsign:", softsign(z))
print("Softmax:", softmax(z))



import numpy as np
import matplotlib.pyplot as plt

def binary_step(x):
    return np.where(x >= 0, 1, 0)

def linear(x):
    return x

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def prelu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

def selu(x):
    alpha = 1.67326324
    scale = 1.05070098
    return scale * np.where(x > 0, x, alpha * (np.exp(x) - 1))

def softplus(x):
    return np.log1p(np.exp(x))

def softsign(x):
    return x / (1 + np.abs(x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

z = np.linspace(-10, 10, 200)

functions = {
    "Binary Step": binary_step,
    "Linear": linear,
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "ReLU": relu,
    "Leaky ReLU": leaky_relu,
    "PReLU": prelu,
    "ELU": elu,
    "SELU": selu,
    "Softplus": softplus,
    "Softsign": softsign,
    "Softmax": softmax
}

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()

for ax, (name, func) in zip(axes, functions.items()):

    if name == "PReLU":
        y = func(z, alpha=0.1)
    else:
        y = func(z)

    ax.plot(z, y)
    ax.set_title(name)
    ax.grid(True)

plt.tight_layout()
plt.show()