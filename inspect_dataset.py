#!/usr/bin/env python3
"""
Inspect the traffic dataset to understand its structure.
"""
import pandas as pd
import os

print("Inspecting dataset...")
print("=" * 60)

if not os.path.exists("traffic_dataset.csv"):
    print("Dataset not found. Downloading...")
    from download import download_dataset
    download_dataset()

print("\nLoading dataset...")
df = pd.read_csv("traffic_dataset.csv")

print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names: {df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head(10))
print(f"\nData types:")
print(df.dtypes)
print(f"\nDataset info:")
print(df.info())

# Check for junction column
if 'junction' in df.columns:
    print(f"\nJunction statistics:")
    print(f"  Min: {df['junction'].min()}")
    print(f"  Max: {df['junction'].max()}")
    print(f"  Unique: {df['junction'].nunique()}")
    print(f"  Value counts (first 10):")
    print(df['junction'].value_counts().head(10))
else:
    print("\nWARNING: 'junction' column not found!")
    print("Available columns:", df.columns.tolist())

# Check for avgSpeed column
if 'avgSpeed' in df.columns:
    print(f"\navgSpeed statistics:")
    print(f"  Min: {df['avgSpeed'].min()}")
    print(f"  Max: {df['avgSpeed'].max()}")
    print(f"  Mean: {df['avgSpeed'].mean()}")
else:
    print("\nWARNING: 'avgSpeed' column not found!")
    print("Available columns:", df.columns.tolist())
