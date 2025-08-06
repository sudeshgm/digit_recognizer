import pandas as pd
import numpy as np
import torch
import torch.utils
import torch.utils.data
from sklearn.metrics import f1_score


def dataloader(path, shuffle=False):
    dataframe = np.array(pd.read_csv(path),dtype=np.float32)
    if shuffle:
        np.random.shuffle(dataframe)
    y = dataframe[:,0].astype(np.int64)
    x = dataframe[:,1:]
    x[np.isnan(x)] = 0.0
    return x,y

def get_model(in_features,n_class):
    model = torch.nn.Sequential(
        torch.nn.Linear(in_features,512),
        torch.nn.ReLU(),
        torch.nn.Linear(512,128),
        torch.nn.ReLU(),
        torch.nn.Linear(128,32),
        torch.nn.ReLU(),
        torch.nn.Linear(32,n_class)
    )
    return model

def pipeline(epochs,batch_size):
    X,y = dataloader("train.csv", shuffle=True)
    X_train = torch.from_numpy(X[:int(0.8*(len(X)))])
    y_train = torch.from_numpy(y[:int(0.8*(len(X)))])
    X_val = torch.from_numpy(X[int(0.8*(len(X))):])
    y_val = y[int(0.8*(len(X))):]

    train_dataset = torch.utils.data.TensorDataset(X_train,y_train)
    train_data_loader = torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    n_feat = X_train.shape[-1]
    n_classes = 10
    model = get_model(n_feat,n_classes)
    optimizer = torch.optim.Adam(model.parameters())
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(epochs):
        for X_batch, y_batch in train_data_loader: 
            optimizer.zero_grad()
            y_batch_pred = model(X_batch)
            loss = loss_fn(y_batch_pred,y_batch)
            loss.backward()
            optimizer.step()
            print(f"Epoch: {epoch} Loss: {loss}")

    with torch.no_grad():
        y_pred = model(X_val)
        y_pred = torch.argmax(y_pred)
        metric_val = f1_score(y_val,y_pred.numpy())
        print(f"F1 Score: {metric_val}")



if __name__ == "__main__":
    pipeline(epochs=1,batch_size=32)
