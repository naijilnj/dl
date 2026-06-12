# Implementation of Perceptron in Neural Network (NN)


import numpy as np

x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 1])

weights = np.zeros(2)
bias = 0

learning_rate = 0.1
epochs = 5

def step_function(x):
    return 1 if x >= 0 else 0

for epoch in range(epochs):
    print(f"Epoch {epoch+1}:")

    for i in range(len(x)):
        net_input = np.dot(x[i], weights) + bias
        y_pred = step_function(net_input)

        error = y[i] - y_pred

        weights += learning_rate * error * x[i]
        bias += learning_rate * error

        print(f"Input: {x[i]} - Output: {y_pred}")

print("\nFinal Weights:", weights)
print("Final Bias:", bias)

print("\nTesting:")
for i in range(len(x)):
    net_input = np.dot(x[i], weights) + bias
    output = step_function(net_input)
    print(f"Input: {x[i]} - Output: {output}")



import numpy as np

x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 1])

weights = np.zeros(2)
bias = 0

learning_rate = 0.1
epochs = 5

def step_function(x):
    return 1 if x >= 0 else 0

for epoch in range(epochs):
    print(f"Epoch {epoch+1}:")

    for i in range(len(x)):
        net_input = np.dot(x[i], weights) + bias
        y_pred = step_function(net_input)

        error = y[i] - y_pred

        weights += learning_rate * error * x[i]
        bias += learning_rate * error

        print(f"Input: {x[i]} - Output: {y_pred}")

print("\nFinal Weights:", weights)
print("Final Bias:", bias)

print("\nTesting:")
for i in range(len(x)):
    net_input = np.dot(x[i], weights) + bias
    output = step_function(net_input)
    print(f"Input: {x[i]} - Output: {output}")



#3 Variables

import numpy as np

x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 1, 0])

weights = np.zeros(2)
bias = 0

learning_rate = 0.1
epochs = 5

def step_function(x):
    return 1 if x >= 0 else 0

for epoch in range(epochs):
    print(f"Epoch {epoch+1}:")

    for i in range(len(x)):
        net_input = np.dot(x[i], weights) + bias
        y_pred = step_function(net_input)

        error = y[i] - y_pred

        weights += learning_rate * error * x[i]
        bias += learning_rate * error

        print(f"Input: {x[i]} - Output: {y_pred}")

print("\nFinal Weights:", weights)
print("Final Bias:", bias)

print("\nTesting:")
for i in range(len(x)):
    net_input = np.dot(x[i], weights) + bias
    output = step_function(net_input)
    print(f"Input: {x[i]} - Output: {output}")



# OR

import numpy as np

x = np.array([
    [0,0,0],
    [0,0,1],
    [0,1,0],
    [0,1,1],
    [1,0,0],
    [1,0,1],
    [1,1,0],
    [1,1,1]
])

y = np.array([0,1,1,1,1,1,1,1])

weights = np.zeros(3)
bias = 0

learning_rate = 0.1
epochs = 10

def step_function(x):
    return 1 if x >= 0 else 0

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}")

    for i in range(len(x)):
        net_input = np.dot(x[i], weights) + bias
        y_pred = step_function(net_input)

        error = y[i] - y_pred

        weights += learning_rate * error * x[i]
        bias += learning_rate * error

        print(f"Input: {x[i]} Output: {y_pred}")

print("\nFinal Weights:", weights)
print("Final Bias:", bias)

print("\nTesting:")
for i in range(len(x)):
    net_input = np.dot(x[i], weights) + bias
    output = step_function(net_input)
    print(f"Input: {x[i]} Output: {output}")



# AND NOT

import numpy as np

x = np.array([
    [0,0,0],
    [0,0,1],
    [0,1,0],
    [0,1,1],
    [1,0,0],
    [1,0,1],
    [1,1,0],
    [1,1,1]
])

y = np.array([0,0,0,0,1,0,0,0])

weights = np.zeros(3)
bias = 0

learning_rate = 0.1
epochs = 10

def step_function(x):
    return 1 if x >= 0 else 0

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}")

    for i in range(len(x)):
        net_input = np.dot(x[i], weights) + bias
        y_pred = step_function(net_input)

        error = y[i] - y_pred

        weights += learning_rate * error * x[i]
        bias += learning_rate * error

        print(f"Input: {x[i]} Output: {y_pred}")

print("\nFinal Weights:", weights)
print("Final Bias:", bias)

print("\nTesting:")
for i in range(len(x)):
    net_input = np.dot(x[i], weights) + bias
    output = step_function(net_input)
    print(f"Input: {x[i]} Output: {output}")