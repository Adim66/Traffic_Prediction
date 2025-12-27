# Quick Start Guide

## Prerequisites

- Python 3.8+
- pip or conda

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install torch pandas numpy scikit-learn datasets flwr
```

### 2. Download the Dataset

```bash
python download.py
```

This will:
- Download `mugithi/down_sampled_file_traffic_dataset` from Hugging Face
- Save it locally as `traffic_dataset.csv`
- Display statistics about the dataset

**Expected output:**
```
Downloading dataset from Hugging Face: mugithi/down_sampled_file_traffic_dataset
Dataset saved to traffic_dataset.csv
Dataset shape: (500000, 9)
Columns: ['avgSpeed', 'junction', 'TIMESTAMP', 'vehicleCount', 'Year', 'Month', 'Date_no', 'Hour', 'Day']
```

## Running the System

### Option 1: Manual Setup (Recommended for Understanding)

**Terminal 1 - Start the Server:**
```bash
python server.py
```

Expected output:
```
INFO:flwr.server.server:Flower server starting...
INFO:flwr.server.server:Strategy: FedAvg...
INFO:flwr.server.server:Listening on 0.0.0.0:8080
```

**Terminals 2-11 - Start Each Client:**

Terminal 2:
```bash
python client.py --client-id 0
```

Terminal 3:
```bash
python client.py --client-id 1
```

...and so on for clients 2-9.

### Option 2: Automated Setup (Easier)

**Terminal 1 - Start the Server:**
```bash
python server.py
```

**Terminal 2 - Start All Clients Automatically:**
```bash
python luncher_client.py --num-clients 10
```

This will launch all 10 clients with a 1-second delay between each.

## Testing & Verification

### Run Tests

```bash
python test_utils.py
```

This will:
1. Analyze the dataset
2. Test client data distribution
3. Verify LSTM model architecture
4. Test the complete data pipeline

Expected output:
```
======================================================================
TRAFFIC PREDICTION SYSTEM - UTILITY TESTS
======================================================================

======================================================================
DATASET ANALYSIS
======================================================================

Dataset Shape: (500000, 9)
Columns: ['avgSpeed', 'junction', 'TIMESTAMP', ...]
...

✓ Data pipeline test passed!

======================================================================
ALL TESTS COMPLETED SUCCESSFULLY!
======================================================================
```

## System Workflow

```
┌─────────────────────────────────────────────────────────────┐
│                     Server                                  │
│          (Aggregates model updates via FedAvg)             │
└────────────────────┬────────────────────────────────────────┘
                     │
         ┌───────────┼───────────┐
         │           │           │
    ┌────▼────┐ ┌────▼────┐ ┌──▼─────┐
    │ Client 0 │ │ Client 1 │ │ Client 2│ ... (Clients 3-9)
    │Junction  │ │Junction  │ │Junction │
    │0-43      │ │44-87     │ │88-131   │
    └──────────┘ └──────────┘ └────────┘
         │           │           │
         └───────────┼───────────┘
                     │
              ┌──────▼──────┐
              │ Round N:    │
              │ - Train     │
              │ - Evaluate  │
              │ - Send Back │
              └─────────────┘
```

## Key Parameters

### Client Configuration

```bash
python client.py --client-id 0 \
                 --server-address 127.0.0.1:8080 \
                 --seq-len 24 \
                 --batch-size 32 \
                 --device cpu \
                 --num-clients 10 \
                 --use-real-data True
```

**Explanation:**
- `--client-id`: Client number (0-9)
- `--server-address`: Server location
- `--seq-len`: Sequence length (hours of historical data)
- `--batch-size`: Training batch size
- `--device`: `cpu` or `cuda` (if GPU available)
- `--num-clients`: Total clients in the system
- `--use-real-data`: Use dataset (True) or synthetic data (False)

### Launcher Configuration

```bash
python luncher_client.py --num-clients 10 \
                         --server-address 127.0.0.1:8080 \
                         --seq-len 24 \
                         --batch-size 32 \
                         --device cpu \
                         --delay 1.0
```

## Data Distribution Example

With 449 junctions and 10 clients:

```
Client 0: Junctions 0-43      (44 junctions)
Client 1: Junctions 44-87     (44 junctions)
Client 2: Junctions 88-131    (44 junctions)
Client 3: Junctions 132-175   (44 junctions)
Client 4: Junctions 176-219   (44 junctions)
Client 5: Junctions 220-263   (44 junctions)
Client 6: Junctions 264-307   (44 junctions)
Client 7: Junctions 308-351   (44 junctions)
Client 8: Junctions 352-395   (44 junctions)
Client 9: Junctions 396-448   (53 junctions - includes remainder)
```

## Expected Output During Training

### From Server:
```
INFO:flwr.server.strategy:Federated learning round 1/10
INFO:flwr.server.strategy:fit_metrics_aggregated from 10 clients: ...
INFO:flwr.server.strategy:evaluate_metrics_aggregated from 10 clients: ...
```

### From Clients:
```
Client 0: Processing junctions 0 to 43
Client 0: Got 15000 rows from 44 junctions
Prepared time series data:
  Total samples: 14976
  Training samples: 11980
  Validation samples: 2996
```

## Troubleshooting

### "Connection refused"
- Make sure the server is running before starting clients
- Check server address: should match `--server-address` in clients

### "Dataset not found"
```bash
python download.py  # Run this first
```

### Out of Memory
- Reduce `--batch-size` (try 16 or 8)
- Use `--device cpu` instead of GPU
- Reduce `--seq-len`

### CUDA not available
```bash
python client.py --client-id 0 --device cpu
```

## Performance Tips

1. **Use GPU if available:**
   ```bash
   python client.py --client-id 0 --device cuda
   ```

2. **Adjust batch size based on memory:**
   - 64+ GB: batch_size = 128
   - 16-32 GB: batch_size = 64
   - 8-16 GB: batch_size = 32
   - < 8 GB: batch_size = 16

3. **Adjust sequence length:**
   - Longer = more context but slower training
   - Shorter = faster but less context

## Next Steps

1. Analyze results in the logs
2. Modify `--seq-len` to experiment with different lookback periods
3. Try different `--batch-size` values
4. Use `MultivariateLSTMRegressor` for multiple features
5. Adjust server configuration (rounds, learning rate, etc.)

## Files Reference

| File | Purpose |
|------|---------|
| `download.py` | Download dataset and distribute to clients |
| `model.py` | LSTM model definitions |
| `client.py` | Federated learning client |
| `server.py` | Federated learning server |
| `luncher_client.py` | Launch multiple clients |
| `test_utils.py` | Testing and analysis utilities |
| `README.md` | Detailed documentation |

## Support

For issues or questions:
1. Check the README.md for detailed information
2. Run `test_utils.py` to verify setup
3. Check logs for error messages
4. Verify network connectivity between server and clients
