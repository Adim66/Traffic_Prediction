import pandas as pd
from datasets import load_dataset
import numpy as np       # <-- REQUIRED
import os

# Hugging Face dataset URL
HF_DATASET_REPO = "mugithi/down_sampled_file_traffic_dataset"
OUTPUT_FILE = "traffic_dataset.csv"

# Global cache to avoid re-reading the CSV file multiple times
_dataset_cache = None
_cache_lock = None

def _init_cache():
    """Initialize the cache lock."""
    global _cache_lock
    if _cache_lock is None:
        import threading
        _cache_lock = threading.Lock()

def download_dataset(output_file=OUTPUT_FILE):
    """
    Download the traffic dataset from Hugging Face.
    
    Args:
        output_file (str): Path to save the downloaded CSV file
        
    Returns:
        pd.DataFrame: The downloaded dataset
    """
    print(f"Downloading dataset from Hugging Face: {HF_DATASET_REPO}")
    
    # Load dataset from Hugging Face
    dataset = load_dataset(HF_DATASET_REPO, split="train")
    
    # Convert to pandas DataFrame
    df = dataset.to_pandas()
  
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"Dataset saved to {output_file}")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    return df

def get_client_data(client_id, num_clients=10, dataset_file=OUTPUT_FILE):
    """
    Get the dataset partition assigned to a specific client based on junctions.
    Each client gets a contiguous portion of the actual junctions in the dataset.
    Uses global caching to avoid re-reading the CSV file.

    Args:
        client_id (int): The ID of the client (0-9)
        num_clients (int): Total number of clients (default: 10)
        dataset_file (str): Path to the downloaded dataset CSV

    Returns:
        pd.DataFrame: The dataset partition for this client
    """
    global _dataset_cache
    _init_cache()
    
    # Load dataset once and cache it
    with _cache_lock:
        if _dataset_cache is None:
            if not os.path.exists(dataset_file):
                print(f"Dataset file not found. Downloading...")
                df = download_dataset(dataset_file)
            else:
                print(f"[CACHE] Loading dataset from {dataset_file}...")
                df = pd.read_csv(dataset_file)
                print(f"[CACHE] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            _dataset_cache = df
        else:
            print(f"[CACHE] Using cached dataset ({_dataset_cache.shape[0]} rows)")
    
    df = _dataset_cache

    # Get sorted list of unique junctions
    unique_junctions = sorted(df['junction'].unique())

    # Split junctions into approximately equal parts
    junctions_per_client = np.array_split(unique_junctions, num_clients)

    # Get junctions assigned to this client
    client_junctions = junctions_per_client[client_id]

    # Filter data for these junctions
    client_data = df[df['junction'].isin(client_junctions)].copy()

    print(f"Client {client_id}: Got {len(client_data)} rows from {len(client_junctions)} junctions "
          f"(junctions {client_junctions[0]}-{client_junctions[-1]})")

    return client_data

if __name__ == "__main__":
    # Example usage
    df = download_dataset()
    
    # Show data info
    print("\n" + "="*50)
    print("Dataset Information:")
    print("="*50)
    print(df.info())
    print("\nFirst few rows:")
    print("head")
    print(df.head(10))
    print("\nDataset Description:")
    print(df.describe())
    print("\nDataset Columns:")
    print(df.columns)
    print(f"\nUnique junctions: {df['junction'].nunique()}")
    print(f"Junction range: {df['junction'].min()} to {df['junction'].max()}")
    
    # Example: Get data for client 0
    print("\n" + "="*50)
    print("Example - Client 0 Data:")
    print("="*50)
    client_0_data = get_client_data(client_id=0)
    print(client_0_data.head())
    print(f"Client 0 data shape: {len(client_0_data)} rows")
