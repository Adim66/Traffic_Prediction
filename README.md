# Federated Traffic Prediction System

This is a federated learning system for traffic speed prediction using LSTM neural networks. Each client is assigned a portion of the traffic dataset based on junction IDs and trains locally on their data.

## Dataset

- **Source**: Hugging Face - `mugithi/down_sampled_file_traffic_dataset`
- **Total Junctions**: 449
- **Number of Clients**: 10 (configurable)
- **Junction Distribution**: Each client gets approximately 449/10 = 44-45 consecutive junctions
- **Dataset Columns**:
  - `avgSpeed`: Average speed at the junction
  - `junction`: Junction ID (0-448)
  - `TIMESTAMP`: Timestamp of the observation
  - `vehicleCount`: Number of vehicles
  - `Year`, `Month`, `Date_no`, `Hour`, `Day`: Temporal features

## Architecture

### Files

1. **`download.py`** - Dataset management
   - `download_dataset()`: Downloads the dataset from Hugging Face and saves locally
   - `get_client_data()`: Gets the junction-based partition for each client

2. **`model.py`** - Neural network models
   - `LSTMRegressor`: Univariate LSTM (predicts one feature)
   - `MultivariateLSTMRegressor`: Multivariate LSTM with optional attention

3. **`client.py`** - Federated learning client
   - `TimeSeriesDataset`: PyTorch dataset for time series data
   - `prepare_client_data()`: Prepares sequences from raw data
   - `TrafficClient`: Flower federated learning client

4. **`server.py`** - Federated learning server
   - Uses Flower framework for federated averaging (FedAvg)

5. **`luncher_client.py`** - Client launcher script

## Installation

```bash
pip install torch torchvision torchaudio
pip install flwr
pip install pandas
pip install scikit-learn
pip install datasets huggingface_hub
```

## Usage

### Step 1: Download the Dataset

```bash
python download.py
```

This will:
- Download the dataset from Hugging Face
- Save it as `traffic_dataset.csv`
- Display dataset statistics

### Step 2: Start the Server

In one terminal:

```bash
python server.py
```

The server will wait for clients to connect and perform 10 rounds of federated learning.

### Step 3: Start Clients

In separate terminals, start each of the 10 clients:

```bash
# Client 0
python client.py --client-id 0 --server-address 127.0.0.1:8080

# Client 1
python client.py --client-id 1 --server-address 127.0.0.1:8080

# ... and so on for clients 2-9
```

Or use the launcher script:

```bash
python luncher_client.py --num-clients 10
```

### Client Options

```bash
python client.py --client-id <id> \
                 --server-address <host:port> \
                 --seq-len 24 \
                 --batch-size 32 \
                 --device cpu \
                 --num-clients 10 \
                 --use-real-data True
```

**Parameters**:
- `--client-id`: Client ID (0-9)
- `--server-address`: Server address (default: 127.0.0.1:8080)
- `--seq-len`: Sequence length for LSTM (default: 24)
- `--batch-size`: Batch size for training (default: 32)
- `--device`: Device to use - 'cpu' or 'cuda' (default: cpu)
- `--num-clients`: Total number of clients (default: 10)
- `--use-real-data`: Use real dataset or synthetic data (default: True)

## Data Distribution

Each client receives a contiguous range of junctions:

```
Client 0: Junctions 0-43
Client 1: Junctions 44-87
Client 2: Junctions 88-131
...
Client 9: Junctions 404-448
```

This distribution is handled automatically by the `get_client_data()` function based on `client_id`.

## Model Details

### LSTMRegressor (Default)

- **Input**: (batch_size, seq_len, n_features)
- **Hidden size**: 64
- **Layers**: 2
- **Dropout**: 0.1
- **Output**: (batch_size, 1) - next timestep prediction

### Multivariate LSTM (Optional)

For models using multiple features:
- **Input**: (batch_size, seq_len, n_features)
- **Hidden size**: 128
- **Layers**: 3
- **Optional attention**: Multi-head attention mechanism
- **Output**: (batch_size, n_outputs)

## Training Process

1. **Local Training**: Each client trains on their junction partition
2. **Aggregation**: Server collects model updates from all clients
3. **Federated Averaging**: Server averages the model weights
4. **Distribution**: Updated global model sent back to clients
5. **Repeat**: Process continues for configured rounds

**Server Configuration** (in `server.py`):
- **Number of rounds**: 10
- **Min fit clients**: 10
- **Min evaluate clients**: 10
- **Fraction fit**: 1.0 (all clients participate)
- **Fraction evaluate**: 1.0 (all clients evaluate)

## Data Preprocessing

1. **Sorting**: Data sorted by junction and timestamp
2. **Normalization**: StandardScaler used for normalization
3. **Sequencing**: Creates overlapping sequences of length `seq_len`
4. **Train/Val Split**: 80% training, 20% validation

## Troubleshooting

### "Dataset file not found"
Run `python download.py` first to download the dataset.

### "No data for client"
This occurs if a client has no junctions in its range. This shouldn't happen with 449 junctions and 10 clients, but you can verify:
```python
from download import get_client_data
data = get_client_data(client_id=0)
print(data.shape)
```

### CUDA Memory Issues
Use `--device cpu` or reduce `--batch-size`.

### Connection Refused
Ensure the server is running before starting clients.

## Example Output

```
Client 0: Processing junctions 0 to 43
Client 0: Got 15000 rows from 44 junctions
Prepared time series data:
  Total samples: 14976
  Training samples: 11980
  Validation samples: 2996
  Sequence length: 24
```

## Performance Metrics

The system tracks:
- **MSE Loss**: Mean Squared Error on validation set
- **Training samples per client**: Varies by junction activity
- **Number of junctions per client**: ~44-45

## Advanced Usage

### Using Multivariate Features

To use multiple input features instead of just `avgSpeed`:

1. Modify `client.py` `prepare_client_data()` to include multiple columns
2. Update model initialization:
   ```python
   from model import MultivariateLSTMRegressor
   model = MultivariateLSTMRegressor(
       n_features=5,  # avgSpeed, vehicleCount, Hour, Month, Day
       hidden_size=128,
       num_layers=3,
       attention=True
   )
   ```

### Custom Sequence Length

Different sequence lengths (in hours):
- `--seq-len 24`: 1 day of hourly data
- `--seq-len 168`: 1 week of hourly data
- `--seq-len 720`: 1 month of hourly data

## License

MIT License
