# model.py
import torch
import torch.nn as nn

class LSTMRegressor(nn.Module):
    """
    LSTM for traffic prediction.
    
    Input shape: (batch, seq_len, n_features)
    - n_features=1 for univariate (avgSpeed only)
    - n_features>1 for multivariate (avgSpeed, vehicleCount, etc.)
    
    Output: (batch, 1) -> next-step prediction
    """
    def __init__(self, n_features=1, hidden_size=128, num_layers=2, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_features = n_features
        
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        
        # Fully connected layers for prediction
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)
        
       
 
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: (batch, seq_len, n_features)
            
        Returns:
            out: (batch, 1) - prediction for next time step
        """
        # LSTM forward
        out, (h_n, c_n) = self.lstm(x)  # out: (batch, seq_len, hidden_size)
        
        # Use the last hidden state
        last_out = out[:, -1, :]  # (batch, hidden_size)
        
        # Fully connected layers
        x = self.fc1(last_out)
        x = self.relu(x)
        x = self.fc2(x)
        

        
        return x

class MultivariateLSTMRegressor(nn.Module):
    """
    Multivariate LSTM that can use multiple input features and predict multiple outputs.
    
    Input shape: (batch, seq_len, n_features)
    Output: (batch, n_outputs) or (batch, 1) for single output
    """
    def __init__(self, n_features=5, hidden_size=128, num_layers=3, 
                 dropout=0.2, n_outputs=1, attention=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_features = n_features
        self.n_outputs = n_outputs
        self.attention = attention
        
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        
        if attention:
            self.attention_layer = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=4,
                batch_first=True
            )
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, n_outputs)

    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: (batch, seq_len, n_features)
            
        Returns:
            out: (batch, n_outputs)
        """
        # LSTM forward
        out, (h_n, c_n) = self.lstm(x)  # out: (batch, seq_len, hidden_size)
        
        # Apply attention if enabled
        if self.attention:
            attn_out, _ = self.attention_layer(out, out, out)
            out = out + attn_out  # residual connection
        
        # Use the last hidden state
        last_out = out[:, -1, :]  # (batch, hidden_size)
        
        # Fully connected layers with dropout
        x = self.fc1(last_out)
        x = self.relu(x)
        x = self.dropout_layer(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout_layer(x)
        x = self.fc3(x)
        
        return x
import torch
import torch.nn as nn

# model.py
import torch
import torch.nn as nn

class MLPRegressor(nn.Module):
    def __init__(self, seq_len, n_features, hidden_sizes=[64,32]):
        super().__init__()
        self.input_size = seq_len * n_features
        layers = []
        last_size = self.input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(last_size, h))
            layers.append(nn.ReLU())
            last_size = h
        layers.append(nn.Linear(last_size, 1))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = x.view(batch_size, -1)
        return self.net(x)

    
class SimpleRNNRegressor(nn.Module):
    def __init__(self, n_features=7, hidden_size=64, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(input_size=n_features, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        return self.fc(last)
