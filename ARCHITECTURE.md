# System Architecture Diagrams

## Overview Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    TRAFFIC PREDICTION SYSTEM                     │
│                   (Federated Learning with LSTM)                 │
└─────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────┐
│    Hugging Face Dataset              │
│  (mugithi/down_sampled_file_dataset) │
│  • 449 junctions                     │
│  • ~500K+ rows                       │
│  • Columns: avgSpeed, junction,      │
│    TIMESTAMP, vehicleCount, etc.     │
└────────────┬─────────────────────────┘
             │
             │ download_dataset()
             ▼
┌──────────────────────────────────────┐
│      traffic_dataset.csv             │
│      (Local cache)                   │
└────────────┬─────────────────────────┘
             │
             │ get_client_data(client_id)
             │
    ┌────────┴───────────┬──────────────┬──────────────┐
    │                    │              │              │
    ▼                    ▼              ▼              ▼
┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐
│ Client0 │  │ Client1 │  │ Client2 │  │ Client N│
│ 0-43        44-87 │  │   88-131   │    .... 
└────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘
     │            │            │            │
     │ prepare_client_data()    │            │
     │                          │            │
     ▼                          ▼            ▼
┌──────────────┐        ┌──────────────┐  ┌──────────────┐
│ TimeSeriesDS │        │ TimeSeriesDS │  │ TimeSeriesDS │
│ • Train X,y  │        │ • Train X,y  │  │ • Train X,y  │
│ • Val X,y    │        │ • Val X,y    │  │ • Val X,y    │
└──────┬───────┘        └──────┬───────┘  └──────┬───────┘
       │                       │                 │
       │ DataLoader           │ DataLoader      │ DataLoader
       ▼                       ▼                 ▼
┌──────────────┐        ┌──────────────┐  ┌──────────────┐
│ LSTM Model   │        │ LSTM Model   │  │ LSTM Model   │
│ (Same arch)  │        │ (Same arch)  │  │ (Same arch)  │
└──────┬───────┘        └──────┬───────┘  └──────┬───────┘
       │                       │                 │
       │ fit() / evaluate()     │                 │
       │                       │                 │
       ▼                       ▼                 ▼
    ┌───────────────────────────────────────────────┐
    │        Flower Federated Learning             │
    │              (get_parameters)                │
    └────────────────┬──────────────────────────────┘
                     │
                     │ Model weights (numpy arrays)
                     ▼
    ┌────────────────────────────────────┐
    │    Flower Server                   │
    │  • FedAvg Strategy                 │
    │  • Aggregates weights from clients │
    │  • Computes global loss            │
    │  • 10 rounds                       │
    └────────────────┬───────────────────┘
                     │
                     │ Aggregated weights
                     ▼
    ┌────────────────────────────────────┐
    │    Global Model                    │
    │  (Sent back to all clients)        │
    └────────────────────────────────────┘
```

## Data Distribution (449 Junctions → 10 Clients)

```
Total Junctions: 449
Clients: 10
Junctions per client: ~44-45

┌─────────────────────────────────────────────────────────────┐
│                     JUNCTION DISTRIBUTION                   │
├─────────────────────────────────────────────────────────────┤
│ Client 0:   [0  ..  43 ]  = 44 junctions                   │
│ Client 1:   [44 ..  87 ]  = 44 junctions                   │
│ Client 2:   [88 .. 131 ]  = 44 junctions                   │
│ Client 3:   [132.. 175 ]  = 44 junctions                   │
│ Client 4:   [176.. 219 ]  = 44 junctions                   │
│ Client 5:   [220.. 263 ]  = 44 junctions                   │
│ Client 6:   [264.. 307 ]  = 44 junctions                   │
│ Client 7:   [308.. 351 ]  = 44 junctions                   │
│ Client 8:   [352.. 395 ]  = 44 junctions                   │
│ Client 9:   [396.. 448 ]  = 53 junctions (includes rem.)   │
├─────────────────────────────────────────────────────────────┤
│ Total: 449 junctions distributed to 10 clients              │
└─────────────────────────────────────────────────────────────┘

Algorithm:
  for client_id in range(10):
      start = client_id * (449 // 10)           # 0, 44, 88, ...
      end = (client_id + 1) * (449 // 10)       # 44, 88, 132, ...
      if client_id == 9:
          end = 449                              # Last client gets remainder
      client_data = filter(start ≤ junction < end)
```

## LSTM Model Architecture

```
UNIVARIATE LSTM (Default)
═════════════════════════════════════════════════════════════

Input: (batch_size=32, seq_len=24, n_features=7)
         ↓
┌──────────────────────────────────────┐
│  LSTM Layer 1                        │
│  • input_size: 7                     │
│  • hidden_size: 128                  │
│  • num_layers: 1                     │
│  • dropout: 0.1                      │
│  Output: (32, 24, 64)                │
└──────────┬───────────────────────────┘
           ↓
┌──────────────────────────────────────┐
│  LSTM Layer 2                        │
│  • input_size: 128                  │
│  • hidden_size: 128                   │
│  • num_layers: 1                     │
│  • dropout: 0.0 (last layer)         │
│  Output: (32, 24, 64)                │
└──────────┬───────────────────────────┘
           ↓
    Take last timestep
    (32, 1, 64) → (32, 64)
           ↓
┌──────────────────────────────────────┐
│  Dense Layer 1 (FC)                  │
│  • input: 128                         │
│  • output: 32                        │
│  • activation: ReLU                  │
│  Output: (32, 32)                    │
└──────────┬───────────────────────────┘
           ↓
┌──────────────────────────────────────┐
│  Dense Layer 2 (Output)              │
│  • input: 32                         │
│  • output: 1                         │
│  Output: (32, 1)                     │
└──────────┬───────────────────────────┘
           ↓
Output: (batch_size=32, output=1)

Total parameters: ~13,000


MULTIVARIATE LSTM (Advanced)
═════════════════════════════════════════════════════════════

Input: (batch_size=32, seq_len=24, n_features=5)
        [avgSpeed, vehicleCount, Hour, Month, Day]
         ↓
┌──────────────────────────────────────┐
│  LSTM Layers (1-3)                   │
│  • input_size: 5 → 128 → 128 → 128   │
│  • hidden_size: 128                  │
│  • num_layers: 3                     │
│  • dropout: 0.2                      │
│  Output: (32, 24, 128)               │
└──────────┬───────────────────────────┘
           ↓
     (Optional) Multi-head Attention
     • heads: 4
     • embed_dim: 128
     • Residual connection
           ↓
    Take last timestep
    (32, 128)
           ↓
┌──────────────────────────────────────┐
│  Dense Layer 1                       │
│  • input: 128 → output: 64           │
│  • activation: ReLU                  │
│  • dropout: 0.2                      │
│  Output: (32, 64)                    │
└──────────┬───────────────────────────┘
           ↓
┌──────────────────────────────────────┐
│  Dense Layer 2                       │
│  • input: 64 → output: 32            │
│  • activation: ReLU                  │
│  • dropout: 0.2                      │
│  Output: (32, 32)                    │
└──────────┬───────────────────────────┘
           ↓
┌──────────────────────────────────────┐
│  Dense Layer 3 (Output)              │
│  • input: 32 → output: 1             │
│  Output: (32, 1)                     │
└──────────┬───────────────────────────┘
           ↓
Output: (batch_size=32, n_outputs=1)

Total parameters: ~100,000+
```

## Federated Learning Workflow

```
FEDERATED LEARNING PROCESS (10 ROUNDS)
═══════════════════════════════════════════════════════════════

Round 1:

    ┌─────────────────────────────────────────────────┐
    │  Step 1: Server sends initial model             │
    │          weights to all clients                 │
    │  Model: random initialization                   │
    └─────────────────┬───────────────────────────────┘
                      │
    ┌─────────────────▼───────────────────────────────┐
    │  Step 2: Clients receive weights                │
    │          set_parameters(weights)                │
    └────────┬────────────────────────┬────────┬──────┘
             │                        │        │
    ┌────────▼────────┐  ┌───────────▼──┐  ┌─▼──────────┐
    │ Client 0        │  │ Client 1      │  │ Client ..  │
    │ ├─ Load weights │  │ ├─ Load       │  │            │
    │ ├─ Train local  │  │ ├─ Train      │  │            │
    │ │ - 1 epoch     │  │ │ - 1 epoch   │  │            │
    │ │ - Batch size32│  │ │ - Batch32   │  │            │
    │ ├─ Evaluate     │  │ ├─ Evaluate   │  │            │
    │ │ - MSE loss    │  │ │ - MSE loss  │  │            │
    │ └─ Get weights  │  │ └─ Get weights│  │            │
    └────────┬────────┘  └────────┬──────┘  └─┬──────────┘
             │                    │           │
    ┌────────▼────────────────────▼───────────▼────────┐
    │  Step 3: Server aggregates weights (FedAvg)      │
    │                                                   │
    │  global_weights = Σ(client_weights) / n_clients  │
    │  global_loss = Σ(client_loss) / n_clients        │
    └────────┬───────────────────────────────────────┘
             │
    ┌────────▼───────────────────────────────────────┐
    │  Step 4: New global model                       │
    │  Ready for round 2 → 10                         │
    └────────┬───────────────────────────────────────┘
             ▼
         Round 2, 3, ..., 10
         (same process)
             ▼
    ┌─────────────────────────────────────────────────┐
    │  Final: Global model after 10 rounds            │
    │  Model ready for inference on any junction      │
    └─────────────────────────────────────────────────┘
```

## Time Series Data Preparation

```
RAW TRAFFIC DATA
═══════════════════════════════════════════════════════════════

DataFrame (thousands of rows):
┌─────────┬───────┬────────┬──────────┬─────┬─────┐
│junction │TIMESTAMP│avgSpeed│vehicleCount│Hour│...  │
├─────────┼───────┼────────┼──────────┼─────┼─────┤
│    5    │1/1 0:00│  50.2  │   150    │  0  │...  │
│    5    │1/1 1:00│  48.5  │   130    │  1  │...  │
│    5    │1/1 2:00│  52.1  │   160    │  2  │...  │
│   ...   │  ...  │  ...   │   ...    │ ... │...  │
│    5    │1/1 23:00│ 51.8  │   145    │ 23  │...  │
│    6    │1/1 0:00│  49.9  │   155    │  0  │...  │
│   ...   │  ...  │  ...   │   ...    │ ... │...  │
└─────────┴───────┴────────┴──────────┴─────┴─────┘
           ▼
      Step 1: Sort by junction & timestamp
      Step 2: Extract avgSpeed column
      Step 3: Normalize (StandardScaler)
           ▼
NORMALIZED TIME SERIES
═══════════════════════════════════════════════════════════════

normalized_speeds = [-0.15, -0.32, 0.05, ..., 0.08]

           ▼
      Step 4: Create overlapping sequences
      seq_len = 24 hours
           ▼
SEQUENCES FOR LSTM
═══════════════════════════════════════════════════════════════

Sequence 1: X=[t0, t1, ..., t23] → y=[t24]  (predict t24)
Sequence 2: X=[t1, t2, ..., t24] → y=[t25]  (predict t25)
Sequence 3: X=[t2, t3, ..., t25] → y=[t26]  (predict t26)
...
Sequence N: X=[tn, tn+1, ..., tn+23] → y=[tn+24]

           ▼
PYTORCH DATASET
═══════════════════════════════════════════════════════════════

X shape: (num_sequences, 24, 1)
y shape: (num_sequences, 1)

Example:
  X[0] = [[0.1], [-0.2], [0.3], ..., [0.05]]  (24 timesteps)
  y[0] = [[0.08]]  (next timestep)

           ▼
TRAIN/VAL SPLIT (80/20)
═══════════════════════════════════════════════════════════════

X_train shape: (0.8 × num_sequences, 24, 1)
y_train shape: (0.8 × num_sequences, 1)
X_val shape: (0.2 × num_sequences, 24, 1)
y_val shape: (0.2 × num_sequences, 1)

           ▼
DATALOADER BATCHES (batch_size=32)
═══════════════════════════════════════════════════════════════

Batch 1: X_batch shape (32, 24, 1), y_batch shape (32, 1)
Batch 2: X_batch shape (32, 24, 1), y_batch shape (32, 1)
...
Batch N: X_batch shape (B, 24, 1), y_batch shape (B, 1)
         (where B ≤ 32)

           ▼
      Ready for LSTM training!
```

## File Structure

```
Traffic_Prediction/
│
├── 📄 client.py                    ← Federated learning client
│   ├── TimeSeriesDataset           (PyTorch Dataset)
│   ├── prepare_client_data()       (Data preprocessing)
│   └── TrafficClient               (Flower client class)
│
├── 📄 server.py                    ← Federated learning server
│   └── FedAvg strategy             (Aggregation)
│
├── 📄 model.py                     ← LSTM models
│   ├── LSTMRegressor               (Univariate)
│   └── MultivariateLSTMRegressor   (Multivariate with attention)
│
├── 📄 download.py                  ← Dataset management
│   ├── download_dataset()          (HuggingFace → CSV)
│   └── get_client_data()           (Distribution)
│
├── 📄 luncher_client.py            ← Multi-client launcher
│   └── launch_clients()            (Subprocess management)
│
├── 📄 test_utils.py                ← Testing utilities
│   ├── analyze_dataset()
│   ├── test_client_distribution()
│   ├── test_lstm_model()
│   └── test_data_pipeline()
│
├── 📋 requirements.txt             ← Dependencies
│
├── 📖 README.md                    ← Full documentation
├── 🚀 QUICKSTART.md                ← Quick start guide
├── 📚 IMPLEMENTATION.md            ← Implementation details
└── 🔧 ADVANCED.md                  ← Advanced examples

Generated files:
├── traffic_dataset.csv             ← Downloaded dataset (after download.py)
└── [model files]                   ← Saved models (optional)
```

## Execution Flow

```
User Command:
python luncher_client.py --num-clients 10

   │
   ▼
┌───────────────────────────────┐
│ Parse arguments               │
│ num_clients=10                │
│ seq_len=24                    │
│ batch_size=32                 │
│ device=cpu                    │
│ delay=1.0                     │
└───────────┬─────────────────┘
            │
            ▼
   ┌────────────────────────┐
   │ For each client_id:    │
   │   0 → 9                │
   └────────┬───────────────┘
            │
    ┌───────┴────────┐
    │                │
    ▼ (client=0)     ▼ (client=1)  ... (client=9)
  ┌──────────┐     ┌──────────┐
  │spawn:    │     │spawn:    │
  │python    │     │python    │
  │client.py │ +1s │client.py │
  │--client-id 0   │--client-id 1
  └────┬─────┘     └────┬─────┘
       │                │
       ▼                ▼
   ┌─────────────────────────────────────┐
   │  Each client connects to server     │
   │  Server address: 127.0.0.1:8080     │
   └─────────────────────────────────────┘
       │                │                 │
       ▼                ▼                 ▼
   ┌─────────────────────────────────────┐
   │  Federated Learning Begins          │
   │  10 rounds of training              │
   └─────────────────────────────────────┘
```

---

For detailed information, see:
- `README.md` - Comprehensive documentation
- `QUICKSTART.md` - Step-by-step guide
- `IMPLEMENTATION.md` - Technical details
- `ADVANCED.md` - Advanced usage examples
