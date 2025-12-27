import flwr as fl
from flwr.server.strategy import FedAvg

import torch
from model import LSTMRegressor, SimpleRNNRegressor, MLPRegressor
import logging
import os
import pandas as pd

import torch.nn as nn


print("CHEMIN DU FICHIER EXECUTE :", os.path.abspath(__file__))


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def detect_n_features(dataset_file="traffic_dataset.csv"):
    if os.path.exists(dataset_file):
        try:
            df = pd.read_csv(dataset_file, nrows=10)
            feature_cols = [col for col in df.columns if col not in ['Day']]
            logger.info(f"Detected {len(feature_cols)} features: {feature_cols}")
            return len(feature_cols)
        except Exception as e:
            logger.warning(f"Feature detection failed: {e}")
            return 7
    return 7


import torch.nn.init as init
'''def initialize_model(model):
    for name, param in model.named_parameters():
        if 'weight_ih' in name:  # input-hidden LSTM weights
            init.kaiming_uniform_(param.data)
        elif 'weight_hh' in name:  # hidden-hidden LSTM weights
            init.orthogonal_(param.data)
        elif 'bias' in name:
            param.data.fill_(0.0)
    # FC layers
    for layer in [model.fc1, model.fc2]:
        init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        if layer.bias is not None:
            layer.bias.data.fill_(0.0)
    return model'''
def initialize_model(model, noise_std=0.01):
    for name, param in model.named_parameters():

        if "weight_ih" in name:
            init.orthogonal_(param.data)
            param.data += noise_std * torch.randn_like(param)

        elif "weight_hh" in name:
            init.orthogonal_(param.data)
            param.data += noise_std * torch.randn_like(param)

        elif "bias" in name:
            param.data.zero_()

    for layer in [model.fc1, model.fc2]:
        init.orthogonal_(layer.weight)
        layer.weight.data += noise_std * torch.randn_like(layer.weight)
        if layer.bias is not None:
            layer.bias.data.zero_()

    return model
def initialize_mlp(model, noise_std=0.01):
    """
    Initialize an MLPRegressor model.
    - Orthogonal initialization for weights + small noise
    - Zero initialization for biases
    """
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            # Orthogonal initialization
            init.orthogonal_(layer.weight)
            layer.weight.data += noise_std * torch.randn_like(layer.weight)
            # Bias zero
            if layer.bias is not None:
                layer.bias.data.zero_()
    return model
def get_initial_parameters(model_type="MLP", seq_len=24, n_features=7):
    if model_type == "MLP":
        model = MLPRegressor(seq_len=seq_len, n_features=n_features)
        model = initialize_mlp(model)
    elif model_type == "RNN":
        model = SimpleRNNRegressor(n_features=n_features)
        model = initialize_model(model)  # uses the LSTM-style initializer
    elif model_type == "LSTM":
        model = LSTMRegressor(n_features=n_features)
        model = initialize_model(model)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    params = [v.detach().cpu().numpy() for v in model.state_dict().values()]
    return fl.common.ndarrays_to_parameters(params)


def main():
    n_features = detect_n_features()
    model_type = "LSTM"  # or "RNN" or "LSTM" or "MLP  "
    
    initial_parameters = get_initial_parameters(model_type=model_type, seq_len=24, n_features=7)

    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=10,
        min_evaluate_clients=10,
        min_available_clients=10,
        initial_parameters=initial_parameters,
    )

    print(f"Server initialized: {model_type} with {n_features} features")
    fl.server.start_server(
        server_address="127.0.0.1:8081", 
        config=fl.server.ServerConfig(num_rounds=4), 
        strategy=strategy
    )


if __name__=="__main__":
    main()
