import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("ggplot")

# ==========================================
# 1. Load dataset
# ==========================================
df = pd.read_csv("traffic_dataset.csv")

print("\n===== HEAD =====")
print(df.head())

print("\n===== INFO =====")
print(df.info())

print("\n===== DESCRIPTION =====")
print(df.describe(include="all"))

# ==========================================
# 2. Check missing values
# ==========================================
print("\n===== Missing Values =====")
print(df.isnull().sum())

# Plot missing values
plt.figure(figsize=(10,4))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Map")
plt.show()

# ==========================================
# 3. Basic statistics for numeric features
# ==========================================
numeric_cols = df.select_dtypes(include=np.number).columns

plt.figure(figsize=(12,6))
df[numeric_cols].hist(bins=30, figsize=(12,6))
plt.tight_layout()
plt.suptitle("Numeric Feature Distributions")
plt.show()

# ==========================================
# 4. Correlation matrix
# ==========================================
plt.figure(figsize=(10,7))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# ==========================================
# 5. Time-series analysis if timestamp exists
# ==========================================
if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp")
    
    print("\n===== TIME RANGE =====")
    print(df["timestamp"].min(), " → ", df["timestamp"].max())

    # Plot traffic vs time (example column: volume)
    if "volume" in df.columns:
        plt.figure(figsize=(14,4))
        plt.plot(df["timestamp"], df["volume"])
        plt.title("Traffic Volume Over Time")
        plt.xlabel("Time")
        plt.ylabel("Volume")
        plt.show()

# ==========================================
# 6. Outlier analysis (Z-score)
# ==========================================
from scipy.stats import zscore
z = np.abs(zscore(df[numeric_cols]))
outliers = (z > 3).sum()

print("\n===== Outlier Count per Column (Z-score > 3) =====")
print(outliers)

# ==========================================
# 7. Feature scaling check
# ==========================================
print("\n===== Min/Max per numeric feature =====")
for col in numeric_cols:
    min_v, max_v = df[col].min(), df[col].max()
    print(f"{col}: min={min_v:.2f}, max={max_v:.2f}")

# ==========================================
# 8. Check if dataset is balanced (e.g., traffic levels)
# ==========================================
if "volume" in df.columns:
    plt.figure(figsize=(8,4))
    sns.boxplot(x=df["volume"])
    plt.title("Traffic Volume Spread")
    plt.show()

# ==========================================
# 9. Sequence preparation preview for LSTM
# ==========================================
def create_sequences(data, seq_length=24):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data.iloc[i:i+seq_length].values
        y = data.iloc[i+seq_length].values
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

print("\n===== LSTM Sequence Preparation Test =====")
test_cols = numeric_cols[:3]  # take first 3 features to test
test_data = df[test_cols].fillna(0)       # just for testing
X_test, y_test = create_sequences(test_data, seq_length=24)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
