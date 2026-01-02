import torch

a = torch.tensor([1,2,3])
b = torch.tensor([[1.,2.],[3.,4.]])
c = a + 5
d = b * 2

print('a:',a)
print('b:\n',b)
print('c:',c)
print('d:\n',d)

x = torch.tensor(2.0,requires_grad=True)
y = x**2 + 3 * x + 1
y.backward()
print("y:",y.item())
print('dy/dx',x.grad)

from torch.utils.data import DataLoader, TensorDataset

X = torch.tensor([1.,2.,3.,4.,5.,6.])
y = torch.tensor([2.,4.,6.,8.,10.,12.])

dataset = TensorDataset(X,y)
dataloader = DataLoader(dataset, batch_size=3, shuffle=True)

for x_batch, y_batch in dataloader:
    print('x_batch:',x_batch)
    print('y_batch:',y_batch)