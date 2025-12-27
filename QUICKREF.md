# Quick Reference Card

## 🚀 Installation (2 minutes)

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset (one-time)
python download.py
```

---

## ⚡ Run System (3 steps)

### Terminal 1: Start Server
```bash
python server.py
```

### Terminal 2: Start All Clients
```bash
python luncher_client.py --num-clients 10
```

**That's it!** Training starts automatically (10 rounds, ~20-30 min on CPU)

---

## 🎛️ Configuration Shortcuts

### For Different Performance Levels

**⚡ Fast (CPU):**
```bash
python luncher_client.py --num-clients 10 --batch-size 32 --seq-len 12
```

**🚀 Fast (GPU):**
```bash
python luncher_client.py --num-clients 10 --batch-size 128 --device cuda --seq-len 24
```

**💪 Accurate (CPU):**
```bash
python luncher_client.py --num-clients 10 --batch-size 32 --seq-len 48
```

**🎯 Accurate (GPU):**
```bash
python luncher_client.py --num-clients 10 --batch-size 256 --device cuda --seq-len 48
```

**🔧 Limited Resources (Laptop):**
```bash
python luncher_client.py --num-clients 5 --batch-size 16 --seq-len 12 --device cpu
```

---

## 📊 Data Distribution

```
449 Junctions → 10 Clients

Client 0: Junctions 0-43 (44 junctions)
Client 1: Junctions 44-87 (44 junctions)
Client 2: Junctions 88-131 (44 junctions)
...
Client 9: Junctions 396-448 (53 junctions)
```

Each client trains locally on their junction range.

---

## 🧪 Testing

```bash
# Verify everything works
python test_utils.py

# Shows:
# ✓ Dataset statistics
# ✓ Client distribution
# ✓ LSTM models work
# ✓ Data pipeline works
```

---

## 🔍 Manual Client Launch (Advanced)

Instead of `luncher_client.py`, launch clients individually:

```bash
# Terminal 1
python server.py

# Terminal 2 (Client 0)
python client.py --client-id 0

# Terminal 3 (Client 1)
python client.py --client-id 1

# ... repeat for clients 2-9
# Each in a separate terminal
```

---

## ⚙️ Key Parameters

### Client Configuration
```bash
--client-id 0              # Client number (0-9)
--server-address 127.0.0.1:8080  # Server location
--seq-len 24              # Sequence length (hours)
--batch-size 32           # Batch size
--device cpu              # cpu or cuda
--num-clients 10          # Total clients
--use-real-data True      # Use dataset (True/False)
```

### Launcher Configuration
```bash
--num-clients 10          # Number of clients
--server-address 127.0.0.1:8080  # Server location
--seq-len 24              # Sequence length
--batch-size 32           # Batch size
--device cpu              # cpu or cuda
--delay 1.0               # Delay between clients (seconds)
```

---

## 📈 Expected Output

### From Server:
```
INFO:flwr.server.server:Flower server starting...
INFO:flwr.server.server:Listening on 0.0.0.0:8080
INFO:flwr.server.strategy:Federated learning round 1/10
INFO:flwr.server.strategy:Aggregated metrics from 10 clients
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

---

## 🔧 Troubleshooting

| Error | Solution |
|-------|----------|
| `Connection refused` | Start server first: `python server.py` |
| `Dataset not found` | Run: `python download.py` |
| `Out of memory` | Reduce batch: `--batch-size 16` |
| `CUDA not available` | Use CPU: `--device cpu` |
| `Port already in use` | Change port or kill existing server |

---

## 📚 Documentation Files

| File | Purpose | Time |
|------|---------|------|
| SUMMARY.md | Overview | 5 min |
| QUICKSTART.md | Setup guide | 10 min |
| README.md | Full docs | 20 min |
| IMPLEMENTATION.md | Technical | 15 min |
| ADVANCED.md | Examples | 20 min |
| ARCHITECTURE.md | Diagrams | 15 min |

---

## 🎯 Common Tasks

### Task: Use GPU
```bash
# Check if available
python -c "import torch; print(torch.cuda.is_available())"

# Run with GPU
python luncher_client.py --device cuda --batch-size 128
```

### Task: Use Different Sequence Length
```bash
# 1 day (24 hours)
python luncher_client.py --seq-len 24

# 2 days (48 hours)
python luncher_client.py --seq-len 48

# 1 week (168 hours)
python luncher_client.py --seq-len 168
```

### Task: Fewer Clients
```bash
# Use 5 clients instead of 10
python luncher_client.py --num-clients 5
```

### Task: Remote Server
```bash
# Local server (default)
python server.py

# Or from other machine
# Update clients to use your IP
python luncher_client.py --server-address YOUR_IP:8080
```

---

## 🏗️ System Architecture

```
Dataset (HuggingFace)
  ↓ download_dataset()
CSV (local cache)
  ↓ get_client_data()
10 Clients (each with junctions)
  ↓ prepare_client_data()
LSTM Training (local)
  ↓ fit() / evaluate()
Model Updates (numpy arrays)
  ↓ Flower Server
FedAvg Aggregation
  ↓
Global Model
  ↓ (Round 1-10)
Final Model
```

---

## 🔑 Key Files

| File | What it does |
|------|-------------|
| `download.py` | Downloads dataset, distributes to clients |
| `client.py` | Client training logic |
| `server.py` | Server aggregation logic |
| `model.py` | LSTM model definitions |
| `luncher_client.py` | Launches multiple clients |
| `test_utils.py` | Testing & analysis utilities |

---

## 💾 Data Flow

```
Raw Data (traffic_dataset.csv)
  ↓ sort by junction, timestamp
Sorted Data
  ↓ normalize (StandardScaler)
Normalized Time Series
  ↓ create sequences (24 hours each)
(N, 24, 1) arrays
  ↓ split 80/20
Training & Validation Sets
  ↓ DataLoader (batch_size=32)
Batches
  ↓
LSTM Model
  ↓
Predictions
```

---

## 🎓 Quick Learning Path

**5 minutes:**
- Read SUMMARY.md
- Understand what system does

**10 minutes:**
- Read QUICKSTART.md
- Install requirements
- Download dataset

**30 minutes:**
- Start server
- Launch clients
- Watch training

**1 hour:**
- Read README.md
- Understand architecture
- Run test_utils.py

**2 hours:**
- Study IMPLEMENTATION.md
- Review source code
- Modify configuration

**4+ hours:**
- Read ADVANCED.md
- Create custom models
- Deploy for predictions

---

## ✅ Verification Checklist

After setup, verify:

- [ ] `requirements.txt` installed: `pip list`
- [ ] Dataset downloaded: `ls -la traffic_dataset.csv`
- [ ] Server starts: `python server.py` (Ctrl+C to stop)
- [ ] Client connects: `python client.py --client-id 0` (with server running)
- [ ] Tests pass: `python test_utils.py`

---

## 🚦 Status Indicators

### Server Running:
```
✓ Listening on 0.0.0.0:8080
✓ Ready for clients
```

### Client Connected:
```
✓ Processing junctions X to Y
✓ Got N rows from M junctions
✓ Ready for training
```

### Training Active:
```
✓ Federated learning round N/10
✓ Aggregated metrics from 10 clients
✓ Loss: XXX
```

### Training Complete:
```
✓ All 10 rounds finished
✓ Global model ready
✓ Use for predictions
```

---

## 💡 Pro Tips

1. **Monitor GPU:** `nvidia-smi` (while training)
2. **Monitor memory:** `htop` (Linux/Mac) or Task Manager (Windows)
3. **Faster training:** Use `--device cuda` if GPU available
4. **More accurate:** Use larger `--seq-len` (24→48 hours)
5. **Faster setup:** Use `--batch-size` appropriate for your RAM

---

## 📞 Need Help?

1. **Quick start?** → Read QUICKSTART.md
2. **Understand system?** → Read README.md
3. **Technical details?** → Read IMPLEMENTATION.md
4. **Advanced usage?** → Read ADVANCED.md
5. **System design?** → Read ARCHITECTURE.md
6. **All docs?** → Read INDEX.md

---

## 🎯 Remember

- ✅ Download dataset first: `python download.py`
- ✅ Start server before clients: `python server.py`
- ✅ Each client gets different junctions (privacy-preserving)
- ✅ Global model is averaged from all clients (FedAvg)
- ✅ Training is fully automated (10 rounds)
- ✅ Model ready for predictions after training

---

## 🚀 Ready to Start?

### Minimum setup (5 min):
```bash
pip install -r requirements.txt
python download.py
python server.py  # Terminal 1
python luncher_client.py  # Terminal 2
```

### Check documentation:
See INDEX.md for all docs or QUICKSTART.md for detailed guide

**That's it! Training starts automatically! 🎉**

---

**Quick Reference v1.0 | November 2025**
