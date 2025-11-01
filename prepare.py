import torch.utils.data as utils
import numpy as np
import torch
import json
import pickle

from dataclasses import dataclass
from sklearn.model_selection import train_test_split

@dataclass
class GraphData:
    num_nodes: int
    adj: torch.Tensor
    L: torch.Tensor
    eigenvectors: torch.Tensor
    eigenvalues: torch.Tensor

class StandardScaler:
    """
    Standard the input
    https://github.com/nnzhan/Graph-WaveNet/blob/master/util.py
    """

    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit_transform(self, data):
        self.mean = data.mean()
        self.std = data.std()

        return (data - self.mean) / self.std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean

def PrepareDataset(dataset='PEMS04', batch_size=48, seq_len=12, pred_len=12, train_propotion=0.7, valid_propotion=0.1):
    
    path = f"datasets/{dataset}/"
    with open(path+'desc.json', 'r') as f:
        js = json.load(f)
    data = np.memmap(path+'data.dat', dtype=np.float32, shape=tuple(js['shape']))    
    x = data # (L, M, D_in) where D_in=1, meaning traffic flow

    with open(path+'adj_mx.pkl', 'rb') as f:
        adj = pickle.load(f,encoding='latin1')
    
    if dataset == 'METR-LA' or dataset == 'PEMS-BAY':
        adj = torch.FloatTensor(adj[2])
    else:
        adj = torch.FloatTensor(adj) + torch.eye(adj.shape[0])
    
    N = adj.shape[0]

    D_inv_sqrt = torch.diag(torch.pow(adj.sum(dim=1), -0.5)) # D^(-1/2)
    norm_lap = torch.eye(N) - D_inv_sqrt @ adj @ D_inv_sqrt
    
    eigenvals, eigenvecs = torch.linalg.eigh(norm_lap)
     
    Gdata = GraphData(
        num_nodes=adj.shape[0],
        adj=adj,
        L=norm_lap,
        eigenvectors=eigenvecs,
        eigenvalues=eigenvals
    )

    time_len = x.shape[0]

    # slid windows
    input_sequences, labels = [], []
    for i in range(time_len - seq_len - pred_len + 1):
        input_sequences.append(x[i:i + seq_len])
        labels.append(x[i + seq_len:i + seq_len + pred_len])
    input_sequences, labels = np.asarray(input_sequences), np.asarray(labels)

    # split the dataset to training and testing sets
    x_train, x_remaining, y_train, y_remaining = train_test_split(
        input_sequences, labels, train_size=train_propotion, shuffle=False
    )
    test_size = (1-valid_propotion-train_propotion)/(1-train_propotion)
    x_val, x_test, y_val, y_test = train_test_split(
        x_remaining, y_remaining, test_size=test_size, shuffle=False
    )
    print('train:',x_train.shape)
    print('valid:', x_val.shape)
    print('test:', x_test.shape)
    
    scaler = StandardScaler(mean=x_train[..., 0].mean(), std=x_train[..., 0].std())
    x_train[..., 0] = scaler.transform(x_train[..., 0])
    x_val[..., 0] = scaler.transform(x_val[..., 0])
    x_test[..., 0] = scaler.transform(x_test[..., 0])

    x_train, y_train = torch.Tensor(x_train), torch.Tensor(y_train)
    x_val, y_val = torch.Tensor(x_val), torch.Tensor(y_val)
    x_test, y_test = torch.Tensor(x_test), torch.Tensor(y_test)

    train_dataset = utils.TensorDataset(x_train, y_train)
    valid_dataset = utils.TensorDataset(x_val, y_val)
    test_dataset = utils.TensorDataset(x_test, y_test)

    train_dataloader = utils.DataLoader(train_dataset, batch_size=batch_size, ) # shuffle=True , drop_last=True
    valid_dataloader = utils.DataLoader(valid_dataset, batch_size=batch_size, )
    test_dataloader = utils.DataLoader(test_dataset, batch_size=batch_size, )

    return train_dataloader, valid_dataloader, test_dataloader, Gdata, scaler

