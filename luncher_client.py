#!/usr/bin/env python3
"""
Launcher script to start multiple federated learning clients.

Usage:
    python luncher_client.py --num-clients 10 --server-address 127.0.0.1:8080
"""

import subprocess
import time
import argparse
import sys
import os

def launch_clients(num_clients=10, server_address="127.0.0.1:8080", 
                   seq_len=24, batch_size=32, device="cpu", delay=2.0,
                   stream_logs=False, log_dir="client_logs", use_real_data=False):
    """
    Launch multiple federated learning clients.
    
    Args:
        num_clients (int): Number of clients to launch
        server_address (str): Server address
        seq_len (int): Sequence length for LSTM
        batch_size (int): Batch size for training
        device (str): Device to use (cpu or cuda)
        delay (float): Delay between launching each client (seconds)
        stream_logs (bool): If True, stream client stdout/stderr to this console
        log_dir (str): Directory to save per-client logs when not streaming
        use_real_data (bool): If True, use real Hugging Face data; else use synthetic
    """
    print(f"Launching {num_clients} federated learning clients...")
    print(f"Server address: {server_address}")
    print(f"Sequence length: {seq_len}")
    print(f"Batch size: {batch_size}")
    print(f"Device: {device}")
    print("=" * 60)
    
    processes = []
    
    try:
        for client_id in range(num_clients):
            cmd = [
                sys.executable,
                "client.py",
                "--client-id", str(client_id),
                "--server-address", server_address,
                "--seq-len", str(seq_len),
                "--batch-size", str(batch_size),
                "--device", device,
                "--num-clients", str(num_clients),
            ]
            
            # Add real data flag if requested
            if use_real_data:
                cmd.append("--use-real-data")
            
            print(f"\n[{client_id}] Starting client {client_id}...")
            print(f"[{client_id}] Command: {' '.join(cmd)}")

            # Decide where to send client stdout/stderr
            if stream_logs:
                # Child inherits stdout/stderr of launcher — logs printed live (may interleave)
                process = subprocess.Popen(cmd)
                print(f"[{client_id}] Client started with PID {process.pid} (streaming logs to console)")
            else:
                # Save client output to per-client log files under log_dir
                os.makedirs(log_dir, exist_ok=True)
                log_path = os.path.join(log_dir, f"client_{client_id}.log")
                log_file = open(log_path, "w", encoding="utf-8")
                process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
                print(f"[{client_id}] Client started with PID {process.pid} (logging to {log_path})")

            processes.append((client_id, process))

            # Delay between launches to avoid connection storms
            if client_id < num_clients - 1:
                if stream_logs:
                    print(f"[*] Waiting {delay} seconds before next client... (streaming)")
                else:
                    print(f"[*] Waiting {delay} seconds before next client... (logs -> {log_path})")
                time.sleep(delay)
        
        print("\n" + "=" * 60)
        print(f"All {num_clients} clients launched successfully!")
        print("Press Ctrl+C to stop all clients.")
        print("=" * 60 + "\n")
        
        # Wait for all processes
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\nShutting down all clients...")
        for client_id, process in processes:
            print(f"[{client_id}] Terminating client with PID {process.pid}...")
            process.terminate()
            try:
                process.wait(timeout=5)
                print(f"[{client_id}] Client terminated.")
            except subprocess.TimeoutExpired:
                print(f"[{client_id}] Force killing client...")
                process.kill()
                process.wait()
                print(f"[{client_id}] Client killed.")
        
        print("\nAll clients shut down.")
        sys.exit(0)
    
    except Exception as e:
        print(f"\nError: {e}")
        print("Cleaning up processes...")
        for client_id, process in processes:
            process.terminate()
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="Launch multiple federated learning clients",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Launch 10 clients locally
  python luncher_client.py --num-clients 10
  
  # Launch 5 clients on a remote server
  python luncher_client.py --num-clients 5 --server-address 192.168.1.100:8080
  
  # Launch clients with custom settings
  python luncher_client.py --num-clients 10 \\
                          --seq-len 48 \\
                          --batch-size 64 \\
                          --device cuda
        """
    )
    
    parser.add_argument(
        "--num-clients",
        type=int,
        default=10,
        help="Number of clients to launch (default: 10)"
    )
    
    parser.add_argument(
        "--server-address",
        type=str,
        default="127.0.0.1:8081",
        help="Server address in format host:port (default: 127.0.0.1:8081)"
    )
    
    parser.add_argument(
        "--seq-len",
        type=int,
        default=24,
        help="Sequence length for LSTM (default: 24)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training (default: 32)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device to use (default: cpu)"
    )
    
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Delay between launching each client in seconds (default: 2.0)"
    )

    parser.add_argument(
        "--stream-logs",
        action="store_true",
        help="Stream client stdout/stderr to this console (may interleave outputs)"
    )

    parser.add_argument(
        "--log-dir",
        type=str,
        default="client_logs",
        help="Directory to save per-client logs when not streaming (default: client_logs)"
    )

    parser.add_argument(
        "--use-real-data",
        action="store_true",
        default=False,
        help="Use real Hugging Face dataset (default: False, use synthetic data)"
    )
    
    args = parser.parse_args()
    
    # Validate server address format
    if ":" not in args.server_address:
        print(f"Error: Invalid server address format: {args.server_address}")
        print("Expected format: host:port (e.g., 127.0.0.1:8080)")
        sys.exit(1)
    
    launch_clients(
        num_clients=args.num_clients,
        server_address=args.server_address,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        device=args.device,
        delay=args.delay,
        stream_logs=args.stream_logs,
        log_dir=args.log_dir,
        use_real_data=args.use_real_data
    )

if __name__ == "__main__":
    main()
