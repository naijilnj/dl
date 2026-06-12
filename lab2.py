# McCullochPitts OR

def or_gate(x1, x2):
    w1 = 1
    w2 = 1
    threshold = 1

    net = x1 * w1 + x2 * w2

    if net >= threshold:
        return 1
    else:
        return 0

inputs = [(0,0), (0,1), (1,0), (1,1)]

print("x1 x2 OR")
for x1, x2 in inputs:
    print(x1, x2, or_gate(x1, x2))



# McCullochPitts XOR

def xor_gate(x1, x2):

    h1 = 1 if (x1 + x2) >= 1 else 0
    h2 = 1 if (x1 + x2) >= 2 else 0
    output = 1 if (h1 == 1 and h2 == 0) else 0

    return output

inputs = [(0,0), (0,1), (1,0), (1,1)]

print("x1 x2 XOR")
for x1, x2 in inputs:
    print(x1, x2, xor_gate(x1, x2))


# OR

def or_gate_3(x1, x2, x3):
    w1 = w2 = w3 = 1
    threshold = 1

    net = x1*w1 + x2*w2 + x3*w3

    if net >= threshold:
        return 1
    else:
        return 0

inputs = [
    (0,0,0),
    (0,0,1),
    (0,1,0),
    (0,1,1),
    (1,0,0),
    (1,0,1),
    (1,1,0),
    (1,1,1)
]

print("x1 x2 x3 OR")

for x1, x2, x3 in inputs:
    print(x1, x2, x3, or_gate_3(x1, x2, x3))


# XOR

def xor_gate_3(x1, x2, x3):

    total = x1 + x2 + x3

    if total % 2 == 1:
        return 1
    else:
        return 0

inputs = [
    (0,0,0),
    (0,0,1),
    (0,1,0),
    (0,1,1),
    (1,0,0),
    (1,0,1),
    (1,1,0),
    (1,1,1)
]

print("x1 x2 x3 XOR")

for x1, x2, x3 in inputs:
    print(x1, x2, x3, xor_gate_3(x1, x2, x3))



#AND

def and_gate_3(x1, x2, x3):

    w1 = w2 = w3 = 1

    theta = 3

    net = x1*w1 + x2*w2 + x3*w3

    if net >= theta:
        return 1
    else:
        return 0

inputs = [
    (0,0,0),
    (0,0,1),
    (0,1,0),
    (0,1,1),
    (1,0,0),
    (1,0,1),
    (1,1,0),
    (1,1,1)
]

print("x1 x2 x3 AND")

for x1, x2, x3 in inputs:
    print(x1, x2, x3, and_gate_3(x1, x2, x3))



import numpy as np


print("Hebbian Learning")

x = np.array([
    [1, 1],
    [1, 0],
    [0, 1],
    [0, 0]
])

y = np.array([1, 1, 0, 0])

weights = np.zeros(2)

learning_rate = 0.1

print("Initial Weights:", weights)

for i in range(len(x)):

    weights = weights + learning_rate * x[i] * y[i]

    print(f"Input: {x[i]}  Target: {y[i]}")
    print(f"Updated Weights: {weights}")

print("\nFinal Weights:", weights)



print("Perceptron Learning")

x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 0, 1])

weights = np.zeros(2)
bias = 0

learning_rate = 0.1

def step_function(x):
    return 1 if x >= 0 else 0

for i in range(len(x)):

    net_input = np.dot(x[i], weights) + bias

    y_pred = step_function(net_input)

    error = y[i] - y_pred

    weights += learning_rate * error * x[i]

    bias += learning_rate * error

    print(f"Input: {x[i]}")
    print(f"Predicted Output: {y_pred}")
    print(f"Error: {error}")
    print(f"Updated Weights: {weights}")
    print(f"Updated Bias: {bias}\n")

print("Final Weights:", weights)
print("Final Bias:", bias)



print("Delta Learning")

x = np.array([1, 2, 3])

target = np.array([2, 4, 6])

weight = 0.0

learning_rate = 0.01

for i in range(len(x)):

    y = weight * x[i]

    error = target[i] - y

    delta_w = learning_rate * error * x[i]

    weight += delta_w

    print(f"Input: {x[i]}")
    print(f"Target: {target[i]}")
    print(f"Predicted: {y}")
    print(f"Error: {error}")
    print(f"Updated Weight: {weight}\n")

print("Final Weight:", weight)