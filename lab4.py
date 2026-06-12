import torch
import torch.nn as nn
import numpy as np


X = np.array([[1,0.2,0.8,0.6]])
trx = torch.tensor(X, dtype=torch.float32)

class PerceptronStack(nn.Module):
  def __init__(self):
    super().__init__()
    self.lay1 = nn.Linear(4, 3, bias = True)
    self.lay2 = nn.Linear(3, 2, bias =True)
    self.act1 = nn.Sigmoid()
    self.act2 = nn.Sigmoid()

  def forward(self,X):
    out = self.lay1(X)
    out = self.act1(out)
    out = self.lay2(out)
    out = self.act2(out)
    return out

model = PerceptronStack()
print(model(trx))


fn = PerceptronStack()

Weight_array = np.array([
    [0.6,0.2,0.8,0.1],
    [0.3,-0.2,0.8,0.3],
    [0.8,0.1,0.3,0.6]
])

bias_array = np.array([0.4, 0, -0.3])

tens = torch.tensor(Weight_array,
                    dtype=torch.float32)
bias1 = torch.tensor(bias_array, dtype=torch.float32)

fn.lay1.weight = nn.Parameter(tens)
fn.lay1.bias = nn.Parameter(bias1)


def fit(X, model):
  yhat = model(X)
  return yhat

y = fit(trx, fn)
print(y)

target = torch.tensor([[0.8,0.1]],
dtype = torch.float32)

def l1norm(y, target):
  l1 = torch.abs(y-target).sum()
  print(l1.item())


def l2norm(y, target):
  l2 = torch.sqrt(torch.sum((y-target)**2))
  print(l2.item())

l1norm(y,target)
l2norm(y,target)


#Problem

X = np.array([[2,5,3,3]])
trx = torch.tensor(X, dtype=torch.float32)

class PerceptronStack(nn.Module):
  def __init__(self):
    super().__init__()
    self.lay1 = nn.Linear(4, 3, bias = True)
    self.lay2 = nn.Linear(3, 2, bias =True)
    self.act1 = nn.Sigmoid()
    self.act2 = nn.Sigmoid()

  def forward(self,X):
    out = self.lay1(X)
    out = self.act1(out)
    out = self.lay2(out)
    out = self.act2(out)
    return out

model = PerceptronStack()
print(model(trx))


fn = PerceptronStack()

Weight_array = np.array([
    [0.1,-0.3,-0.3,0.2],
    [0.3,-0.2,0,0.5],
    [-2.4,0.5,0.4,0.7]
])

bias_array = np.array([0,0,0])

tens = torch.tensor(Weight_array,
                    dtype=torch.float32)
bias1 = torch.tensor(bias_array, dtype=torch.float32)

fn.lay1.weight = nn.Parameter(tens)
fn.lay1.bias = nn.Parameter(bias1)


def fit(X, model):
  yhat = model(X)
  return yhat

y = fit(trx, fn)
print(y)

target = torch.tensor([[0.8,0.1]],
dtype = torch.float32)

def l1norm(y, target):
  l1 = torch.abs(y-target).sum()
  print(l1.item())


def l2norm(y, target):
  l2 = torch.sqrt(torch.sum((y-target)**2))
  print(l2.item())

l1norm(y,target)
l2norm(y,target)