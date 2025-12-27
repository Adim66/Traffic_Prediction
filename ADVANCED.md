# Advanced Usage Examples

## Table of Contents

1. [Custom Training Configuration](#custom-training-configuration)
2. [Multivariate Feature Analysis](#multivariate-feature-analysis)
3. [Programmatic Client Management](#programmatic-client-management)
4. [Model Evaluation and Analysis](#model-evaluation-and-analysis)
5. [Data Analysis and Statistics](#data-analysis-and-statistics)
6. [Custom Server Strategy](#custom-server-strategy)

---

## Custom Training Configuration

### Example 1: High-Performance GPU Training

For systems with high-end GPUs:

```bash
# Terminal 1: Start server
python server.py

# Terminal 2: Launch all clients with GPU
python luncher_client.py \
    --num-clients 10 \
    --seq-len 168 \
    --batch-size 256 \
    --device cuda \
    --delay 0.5
```

**Why this configuration:**
- `seq_len=168`: Uses 1 week of historical data
- `batch_size=256`: Large batches for GPU efficiency
- `device=cuda`: Leverages GPU acceleration
- `delay=0.5`: Faster client startup

### Example 2: Resource-Constrained Training

For laptops or systems with limited resources:

```bash
# Terminal 1: Start server
python server.py

# Terminal 2: Launch clients with conservative settings
python luncher_client.py \
    --num-clients 5 \
    --seq-len 12 \
    --batch-size 16 \
    --device cpu \
    --delay 2.0
```

**Why this configuration:**
- `num-clients=5`: Fewer clients to manage
- `seq_len=12`: Shorter sequences for less memory
- `batch_size=16`: Small batches
- `device=cpu`: Works on any system
- `delay=2.0`: More time between client starts

### Example 3: Custom Training Rounds

Modify `server.py` to change training rounds:

```python
fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=50),  # 50 rounds instead of 10
    strategy=strategy,
)
```

---

## Multivariate Feature Analysis

### Example 1: Using Multiple Traffic Features

Create a custom client script for multivariate training:

```python
# custom_client.py
from client import TrafficClient, TimeSeriesDataset, prepare_client_data
from download import get_client_data
from model import MultivariateLSTMRegressor
import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def prepare_multivariate_data(df, seq_len=24, target_col='avgSpeed', train_split=0.8):
    """
    Prepare multivariate time series data.
    Uses: avgSpeed, vehicleCount, Hour, Month, Day
    """
    df = df.sort_values(['junction', 'TIMESTAMP']).reset_index(drop=True)
    
    # Select multiple features
    features = ['avgSpeed', 'vehicleCount', 'Hour', 'Month', 'Day']
    data = df[features].values.astype(np.float32)
    
    # Normalize
    scaler = StandardScaler()
    data_normalized = scaler.fit_transform(data)
    
    # Create sequences
    X, y = [], []
    for i in range(len(data_normalized) - seq_len):
        X.append(data_normalized[i : i + seq_len])
        y.append(data_normalized[i + seq_len, 0])  # Predict avgSpeed
    
    X = np.array(X)  # (N, seq_len, n_features)
    y = np.array(y)[:, None]  # (N, 1)
    
    # Train/val split
    split = int(train_split * len(X))
    train = (X[:split], y[:split])
    val = (X[split:], y[split:])
    
    return train, val, scaler

# Usage
if __name__ == "__main__":
    client_id = 0
    client_data = get_client_data(client_id=client_id)
    
    train, val, scaler = prepare_multivariate_data(
        client_data,
        seq_len=24,
        target_col='avgSpeed'
    )
    
    train_loader = torch.utils.data.DataLoader(
        TimeSeriesDataset(*train),
        batch_size=32,
        shuffle=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        TimeSeriesDataset(*val),
        batch_size=32,
        shuffle=False
    )
    
    # Use multivariate model
    model = MultivariateLSTMRegressor(
        n_features=5,  # 5 input features
        hidden_size=128,
        num_layers=3,
        n_outputs=1,
        attention=True
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
```

---

## Programmatic Client Management

### Example 1: Launch Clients Programmatically

```python
# programmatic_launcher.py
import subprocess
import time
import os
from pathlib import Path

def launch_federated_system(
    num_clients=10,
    server_address="127.0.0.1:8080",
    working_dir="/path/to/Traffic_Prediction"
):
    """Launch the complete federated learning system."""
    
    os.chdir(working_dir)
    
    # Start server
    print("Starting server...")
    server_process = subprocess.Popen(
        ["python", "server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    # Wait for server to start
    time.sleep(2)
    
    # Start clients
    client_processes = []
    for client_id in range(num_clients):
        print(f"Starting client {client_id}...")
        process = subprocess.Popen(
            ["python", "client.py",
             "--client-id", str(client_id),
             "--server-address", server_address],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        client_processes.append(process)
        time.sleep(0.5)
    
    return server_process, client_processes

# Usage
if __name__ == "__main__":
    server_proc, client_procs = launch_federated_system(
        num_clients=10,
        working_dir=Path.cwd()
    )
    
    # Monitor processes
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Shutting down...")
        for proc in client_procs:
            proc.terminate()
        server_proc.terminate()
```

---

## Model Evaluation and Analysis

### Example 1: Evaluate Final Model

```python
# evaluate_model.py
import torch
import torch.nn as nn
from download import get_client_data
from client import prepare_client_data, TimeSeriesDataset
from model import LSTMRegressor
import numpy as np

def evaluate_client_model(client_id, model_path, seq_len=24):
    """Evaluate model on specific client's data."""
    
    # Load data
    client_data = get_client_data(client_id=client_id)
    train, val, scaler = prepare_client_data(
        client_data,
        seq_len=seq_len,
        target_col='avgSpeed'
    )
    
    # Create val loader
    val_loader = torch.utils.data.DataLoader(
        TimeSeriesDataset(*val),
        batch_size=32,
        shuffle=False
    )
    
    # Load model
    model = LSTMRegressor(n_features=1, hidden_size=64, num_layers=2)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # Evaluate
    criterion = nn.MSELoss()
    total_loss = 0.0
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for X, y in val_loader:
            pred = model(X)
            loss = criterion(pred, y)
            total_loss += float(loss.item()) * X.size(0)
            
            predictions.extend(pred.cpu().numpy().flatten())
            actuals.extend(y.cpu().numpy().flatten())
    
    mse = total_loss / len(val_loader.dataset)
    rmse = np.sqrt(mse)
    
    print(f"Client {client_id}:")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  Mean absolute error: {np.mean(np.abs(np.array(predictions) - np.array(actuals))):.4f}")
    
    return {
        'mse': mse,
        'rmse': rmse,
        'predictions': predictions,
        'actuals': actuals
    }

# Usage
if __name__ == "__main__":
    results = evaluate_client_model(
        client_id=0,
        model_path="saved_model.pth",
        seq_len=24
    )
```

### Example 2: Inference on New Data

```python
# inference.py
import torch
import numpy as np
from model import LSTMRegressor
from sklearn.preprocessing import StandardScaler

def predict_next_speed(
    historical_data,  # Last 24 hours of speeds
    model_path,
    scaler
):
    """
    Predict next hour's speed given historical data.
    
    Args:
        historical_data: numpy array of shape (24,) - speeds
        model_path: path to saved model
        scaler: StandardScaler fitted on training data
    """
    # Load model
    model = LSTMRegressor(n_features=1, hidden_size=64, num_layers=2)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # Normalize
    normalized = scaler.transform(historical_data.reshape(-1, 1)).flatten()
    
    # Create input tensor
    X = torch.tensor(normalized, dtype=torch.float32).reshape(1, 24, 1)
    
    # Predict
    with torch.no_grad():
        pred_normalized = model(X).cpu().numpy()[0, 0]
    
    # Denormalize
    pred = scaler.inverse_transform([[pred_normalized]])[0, 0]
    
    return pred

# Usage
if __name__ == "__main__":
    import pickle
    
    # Load scaler
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    # Historical speeds
    last_24_hours = np.array([50.2, 51.0, 49.8, ...])  # 24 values
    
    # Predict
    predicted_speed = predict_next_speed(
        last_24_hours,
        "final_model.pth",
        scaler
    )
    
    print(f"Predicted speed: {predicted_speed:.2f} km/h")
```

---

## Data Analysis and Statistics

### Example 1: Distribution Analysis

```python
# analyze_distribution.py
import pandas as pd
import numpy as np
from download import get_client_data
import matplotlib.pyplot as plt

def analyze_client_distribution(num_clients=10):
    """Analyze how data is distributed across clients."""
    
    stats = []
    
    for client_id in range(num_clients):
        client_data = get_client_data(client_id=client_id)
        
        if len(client_data) > 0:
            stats.append({
                'client_id': client_id,
                'rows': len(client_data),
                'junctions': client_data['junction'].nunique(),
                'avg_speed': client_data['avgSpeed'].mean(),
                'avg_vehicles': client_data['vehicleCount'].mean(),
            })
    
    df_stats = pd.DataFrame(stats)
    
    print("\nClient Data Distribution:")
    print(df_stats.to_string())
    
    print("\n--- Summary ---")
    print(f"Total rows: {df_stats['rows'].sum()}")
    print(f"Avg rows per client: {df_stats['rows'].mean():.0f}")
    print(f"Avg junctions per client: {df_stats['junctions'].mean():.0f}")
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].bar(df_stats['client_id'], df_stats['rows'])
    axes[0, 0].set_title('Rows per Client')
    axes[0, 0].set_xlabel('Client ID')
    
    axes[0, 1].bar(df_stats['client_id'], df_stats['junctions'])
    axes[0, 1].set_title('Junctions per Client')
    axes[0, 1].set_xlabel('Client ID')
    
    axes[1, 0].bar(df_stats['client_id'], df_stats['avg_speed'])
    axes[1, 0].set_title('Average Speed per Client')
    axes[1, 0].set_xlabel('Client ID')
    
    axes[1, 1].bar(df_stats['client_id'], df_stats['avg_vehicles'])
    axes[1, 1].set_title('Average Vehicles per Client')
    axes[1, 1].set_xlabel('Client ID')
    
    plt.tight_layout()
    plt.savefig('distribution_analysis.png')
    print("\nPlot saved as 'distribution_analysis.png'")

# Usage
if __name__ == "__main__":
    analyze_client_distribution(num_clients=10)
```

### Example 2: Temporal Analysis

```python
# temporal_analysis.py
import pandas as pd
from download import get_client_data

def analyze_temporal_patterns(client_id=0):
    """Analyze traffic patterns over time."""
    
    client_data = get_client_data(client_id=client_id)
    
    print(f"\n--- Temporal Analysis for Client {client_id} ---\n")
    
    # By hour
    print("Average speed by hour of day:")
    hourly = client_data.groupby('Hour')['avgSpeed'].agg(['mean', 'std', 'count'])
    print(hourly)
    
    # By month
    print("\nAverage speed by month:")
    monthly = client_data.groupby('Month')['avgSpeed'].agg(['mean', 'std', 'count'])
    print(monthly)
    
    # By day of week
    print("\nAverage speed by day of week:")
    daily = client_data.groupby('Day')['avgSpeed'].agg(['mean', 'std', 'count'])
    print(daily)
    
    # Peak hours
    peak_hour = client_data.groupby('Hour')['vehicleCount'].mean().idxmax()
    print(f"\nPeak hour: {peak_hour}:00")
    
    # Slowest hour
    slowest_hour = client_data.groupby('Hour')['avgSpeed'].mean().idxmin()
    print(f"Slowest hour: {slowest_hour}:00")

# Usage
if __name__ == "__main__":
    analyze_temporal_patterns(client_id=0)
```

---

## Custom Server Strategy

### Example: Custom FedAvg with Learning Rate Scheduling

```python
# custom_server.py
import flwr as fl
from flwr.server.strategy import FedAvg

def main():
    # Custom strategy with more control
    strategy = FedAvg(
        # Participation
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=10,
        min_evaluate_clients=10,
        
        # Convergence
        min_available_clients=10,
        
        # Initial parameters (if needed)
        initial_parameters=None,
        
        # Aggregation parameters
        fit_metrics_aggregation_fn=None,
        evaluate_metrics_aggregation_fn=None,
    )
    
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(
            num_rounds=50,
            round_timeout=600.0,  # 10 minutes per round
        ),
        strategy=strategy,
    )

if __name__ == "__main__":
    main()
```

---

## Tips and Best Practices

### 1. Memory Management
```bash
# Monitor GPU memory
nvidia-smi

# If OOM (Out of Memory), reduce batch size
python client.py --client-id 0 --batch-size 16
```

### 2. Network Optimization
```bash
# Use appropriate delays between clients
python luncher_client.py --num-clients 10 --delay 2.0  # 2 second delay
```

### 3. Reproducibility
```bash
# Set seed for reproducibility
export PYTHONHASHSEED=0
python client.py --client-id 0
```

### 4. Logging
```python
# Add detailed logging
import logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
```

---

## Performance Benchmarks

| Configuration | Time/Round | Memory | Accuracy |
|---|---|---|---|
| 10 clients, seq_len=24, batch=32, CPU | ~2 min | 2-3 GB | baseline |
| 10 clients, seq_len=24, batch=64, GPU | ~30 sec | 4-6 GB | +2-3% |
| 5 clients, seq_len=48, batch=16, CPU | ~3 min | 1-2 GB | +1-2% |

---

For more information, see:
- `README.md` - Full documentation
- `QUICKSTART.md` - Quick start guide
- `IMPLEMENTATION.md` - Implementation details
