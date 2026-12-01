import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name)

#scalar
scalar = torch.tensor(7)
print(scalar.ndim)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

ran_tensor = torch.rand((3,4), device = device)

def tensor_detail(t):
    print(t)
    print(f"Datatype of tensor: {t.dtype}")
    print(f"Shape of tensor {t.shape}")
    print(f"Device tensor is on: {t.device}")

tensor_detail(ran_tensor)

tensor_A = torch.tensor([[1,2],
                        [3,4],
                        [5,6]])
tensor_B = torch.tensor([[7,8],
                        [9,10],
                        [11,12]])

output = torch.matmul(tensor_A, tensor_B.T)
#print(output.shape)
#print(output)
#print(tensor_A.mean)
#print(torch.mean(tensor_A.type(torch.float32)))
#print(torch.max(tensor_B))
#print(tensor_B.max())

x = torch.arange (1., 11.)
print(x, x.shape)

x_reshaped = x.reshape(5,2)
print(x_reshaped, x_reshaped.shape)