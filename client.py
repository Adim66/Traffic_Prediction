import flwr as fl
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from model import LSTMRegressor , MLPRegressor
from download import get_client_data
import argparse
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

print("Running:", os.path.abspath(__file__))

# -------------------------
# Dataset utility
# -------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def prepare_client_data(df, seq_len=24, target_col='avgSpeed', train_split=0.8, max_samples=50000):
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
    df = df.sort_values(['TIMESTAMP']).reset_index(drop=True)

    feature_cols = [col for col in df.columns if col not in ['Day','TIMESTAMP']]
    X_data = df[feature_cols].values.astype(np.float32)
    y_data = df[[target_col]].values.astype(np.float32)

    scaler_X = StandardScaler() 
    scaler_y = StandardScaler()
    print("Before scaling:")
    print(X_data.mean(), X_data.std())
    print(y_data.mean(), y_data.std())
    print("After scaling:")
    X_scaled = scaler_X.fit_transform(X_data)
    y_scaled = scaler_y.fit_transform(y_data)
    print(X_scaled.mean(), X_scaled.std())
    print(y_scaled.mean(), y_scaled.std())  
 

    X_seq, y_seq = [], []
    for i in range(len(X_scaled) - seq_len):
        X_seq.append(X_scaled[i:i+seq_len])
        y_seq.append(y_scaled[i+seq_len])
    X_seq, y_seq = np.array(X_seq), np.array(y_seq)

    if len(X_seq) > max_samples:
        indices = np.sort(np.random.choice(len(X_seq), max_samples, replace=False))
        X_seq, y_seq = X_seq[indices], y_seq[indices]

    split = int(train_split * len(X_seq))
    train, val = (X_seq[:split], y_seq[:split]), (X_seq[split:], y_seq[split:])
    print(f"Client data: total={len(X_seq)}, train={len(train[0])}, val={len(val[0])}, features={X_seq.shape[2]}")
    return train, val, scaler_X, scaler_y

def make_client_data(seq_len=24, total_len=2000, seed=0, n_features=7):
    rng = np.random.RandomState(seed)
    t = np.arange(total_len)
    data = np.column_stack([
        2.0 * np.sin(2*np.pi*(0.01 + 0.005*(seed%5) + 0.002*f)*t) + rng.normal(0,0.2,total_len)
        for f in range(n_features)
    ])
    X, y = [], []
    for i in range(len(data)-seq_len-1):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len,0])
    X, y = np.array(X), np.array(y)[:, None]
    split = int(0.8*len(X))
    return (X[:split], y[:split]), (X[split:], y[split:])

# -------------------------
# Flower client
# -------------------------
class TrafficClient(fl.client.NumPyClient):
    def __init__(self, model, train_loader, val_loader, device, client_id=0, output_dir="models_output", scaler_y=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = nn.MSELoss()
        self.client_id = client_id
        self.output_dir = output_dir
        self.round_count = 0
        self.scaler_y = scaler_y
        os.makedirs(self.output_dir, exist_ok=True)

    def get_parameters(self):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        keys = list(state_dict.keys())
        new_state = {k: torch.tensor(v) for k,v in zip(keys, parameters)}
        self.model.load_state_dict(new_state, strict=True)

    def train_local(self, epochs, lr):
        self.model.train()
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        print("Starting local training")
        g_round_local_loss=0.0
        for _ in range(epochs):
            for X, y in self.train_loader:
                X, y = X.to(self.device), y.to(self.device)
                output = self.model.forward(X)
                
                
                
                #every input for our batch is of shape( seq_len , features) 
                #soooo
                ## here the tensor for our batch : (batch_size , seq_len , features)
                
                loss = self.criterion(output, y) # vect of losses for this batch : the p.sum of all losses for this batch
                print("Loss:", loss.item()) 
                g_round_local_loss+= loss.item()
                opt.zero_grad()
                loss.backward()
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                         grad_norm = param.grad.norm().item()
                         if grad_norm == 0:
                             print(f"Attention: gradient nul pour {name}")
                    else:
                            print(f"Attention: pas de gradient pour {name}")
                opt.step()
        print("global round local loss:", g_round_local_loss)       

    '''def evaluate_local(self):
        self.model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for X, y in self.val_loader:
                scaler=self.scaler_y
                X=scaler.fit_transform(X)
                y=scaler.fit_transform(y)
                X, y = X.to(self.device), y.to(self.device)
                total += float(self.criterion(self.model(X), y)) * X.size(0)
                count += X.size(0)
        return total / max(1,count)'''
        
    
    def evaluate_local(self):
        self.model.eval()
        losses = []
        with torch.no_grad():
            for X, y in self.train_loader:
                X, y = X.to(self.device), y.to(self.device)
                loss = self.criterion(self.model(X), y).item()
                losses.append(loss)
        r_loss= np.mean(losses)        
        print(f"Client {self.client_id}: Evaluation loss: {np.mean(losses)}")
        print("fist batch loss:", losses[0] if losses else "No data ")
        print("Number of batches evaluated:", len(losses) )
        return r_loss 

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.train_local(int(config.get("local_epochs",1)), float(config.get("lr",3e-3)))
        self.round_count += 1
        print(f"Client {self.client_id}: Round {self.round_count} done")
        return self.get_parameters(),32, {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss = self.evaluate_local()
        if config.get("is_final_round", False):
            torch.save(self.model.state_dict(), os.path.join(self.output_dir, f"client_{self.client_id}_final_model.pth"))
        return float(loss), len(self.val_loader.dataset), {"mse": float(loss)}

# -------------------------
# Data loading helper
# -------------------------
def load_real_data(client_id, num_clients, dataset_file, seq_len, max_samples=50000):
    try:
        df = get_client_data(client_id, num_clients, dataset_file)
        if len(df)==0: return None
        return prepare_client_data(df, seq_len=seq_len, max_samples=max_samples)
    except: return None

# -------------------------
# Entrypoint
# -------------------------
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None: nn.init.zeros_(m.bias)
    if isinstance(m, nn.LSTM):
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", type=int, required=True)
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8081")
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--use-real-data", action="store_true", default=False)
    args = parser.parse_args()

    # Detect features
    n_features = 7
    train, val = make_client_data(seq_len=args.seq_len, seed=args.client_id, n_features=n_features)

    if args.use_real_data:
        real = load_real_data(args.client_id, args.num_clients, "traffic_dataset.csv", args.seq_len)
        if real:
          train, val, scaler_X, scaler_y = real
          n_features = train[0].shape[2]
          print("dfcoumnsa are ", n_features)


    train_loader = DataLoader(TimeSeriesDataset(*train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TimeSeriesDataset(*val), batch_size=args.batch_size, shuffle=False)




    model = LSTMRegressor(n_features=n_features)
    model.apply(init_weights)
    client = TrafficClient(model, train_loader, val_loader, device=torch.device(args.device), client_id=args.client_id, scaler_y=scaler_y)

    fl.client.start_numpy_client(server_address=args.server_address, client=client)

if __name__=="__main__":
    main()
