import socket
import threading
import time
import random
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

# ================= CONFIG =================
NODE_ID = input("Enter Node ID (N1 for master): ")
PORT = int(input("Enter Port: "))
PEERS = input("Enter Peers (IP:PORT comma separated): ").split(',')

HOST = '0.0.0.0'

TARGET_BLOCK_TIME = 10
ALPHA = 0.3
ENERGY_PER_HASH = 1e-9
SIM_STEPS = 50
RUNS = 5
BITCOIN_WINDOW = 20

IS_MASTER = (NODE_ID == "N1")

lock = threading.Lock()
received_results = []

# ================= SERVER =================
def server():
    s = socket.socket()
    s.bind((HOST, PORT))
    s.listen()
    print(f"[{NODE_ID}] Listening on {PORT}")

    while True:
        conn, _ = s.accept()
        data = conn.recv(500000)

        if data:
            try:
                msg = json.loads(data.decode())
                if msg["type"] == "result" and IS_MASTER:
                    df = pd.DataFrame(msg["data"])
                    with lock:
                        received_results.append(df)
                    print(f"[MASTER] Received from {msg['node']}")
            except Exception as e:
                print("[ERROR]", e)

# ================= SEND =================
def send_message(peer, message):
    try:
        ip, port = peer.split(':')
        s = socket.socket()
        s.connect((ip, int(port)))
        s.send(json.dumps(message).encode())
        s.close()
    except:
        pass

# ================= MODELS =================
def run_pow():
    hash_rate = random.uniform(5, 15)
    difficulty = 1000
    last_time = time.time()
    data = []

    for _ in range(SIM_STEPS):
        time.sleep(0.05)
        hash_rate *= random.uniform(0.95, 1.05)

        predicted_time = difficulty / hash_rate
        difficulty *= (TARGET_BLOCK_TIME / predicted_time)

        current = time.time()
        bt = current - last_time
        last_time = current

        data.append([
            bt,
            hash_rate * bt * ENERGY_PER_HASH,
            difficulty,
            1 / bt if bt > 0 else 0,
            abs(bt - TARGET_BLOCK_TIME)
        ])

    return pd.DataFrame(data, columns=["Block Time","Energy","Difficulty","Throughput","Error"])


def run_eaadcf():
    hash_rate = random.uniform(5, 15)
    predicted_hash = hash_rate
    difficulty = 1000
    last_time = time.time()
    data = []

    for _ in range(SIM_STEPS):
        time.sleep(0.05)
        hash_rate *= random.uniform(0.95, 1.05)

        predicted_hash = ALPHA * hash_rate + (1 - ALPHA) * predicted_hash

        predicted_time = difficulty / predicted_hash
        difficulty *= (TARGET_BLOCK_TIME / predicted_time)

        current = time.time()
        bt = current - last_time
        last_time = current

        data.append([
            bt,
            hash_rate * bt * ENERGY_PER_HASH,
            difficulty,
            1 / bt if bt > 0 else 0,
            abs(bt - TARGET_BLOCK_TIME)
        ])

    return pd.DataFrame(data, columns=["Block Time","Energy","Difficulty","Throughput","Error"])


def run_bitcoin():
    hash_rate = random.uniform(5, 15)
    difficulty = 1000
    last_time = time.time()
    window = []
    data = []

    for step in range(SIM_STEPS):
        time.sleep(0.05)
        hash_rate *= random.uniform(0.95, 1.05)

        current = time.time()
        bt = current - last_time
        last_time = current

        window.append(bt)

        if (step + 1) % BITCOIN_WINDOW == 0:
            difficulty *= (BITCOIN_WINDOW * TARGET_BLOCK_TIME) / sum(window)
            window = []

        data.append([
            bt,
            hash_rate * bt * ENERGY_PER_HASH,
            difficulty,
            1 / bt if bt > 0 else 0,
            abs(bt - TARGET_BLOCK_TIME)
        ])

    return pd.DataFrame(data, columns=["Block Time","Energy","Difficulty","Throughput","Error"])

# ================= MULTI RUN =================
def multi_run(func):
    dfs = []
    for i in range(RUNS):
        print(f"{NODE_ID} Run {i+1}/{RUNS}")
        dfs.append(func())
    return pd.concat(dfs, ignore_index=True)

# ================= STATS =================
def compute_stats(df):
    return pd.DataFrame({
        "Mean": df.mean(),
        "Variance": df.var(),
        "Std Dev": df.std(),
        "Median": df.median()
    })

# ================= T-TEST =================
def ttest(pow_df, ea_df, btc_df):
    metrics = pow_df.columns
    rows = []
    for m in metrics:
        _, p1 = ttest_ind(pow_df[m], ea_df[m])
        _, p2 = ttest_ind(pow_df[m], btc_df[m])
        _, p3 = ttest_ind(ea_df[m], btc_df[m])
        rows.append([m, p1, p2, p3])
    return pd.DataFrame(rows, columns=["Metric","PoW vs EA","PoW vs BTC","EA vs BTC"])

# ================= PLOT =================
def plot_all(pow_df, ea_df, btc_df, name):
    for col in pow_df.columns:
        plt.figure()
        plt.plot(pow_df[col], label="PoW")
        plt.plot(ea_df[col], label="EA-ADCF")
        plt.plot(btc_df[col], label="Bitcoin")
        plt.xlabel("Steps")
        plt.ylabel(col)
        plt.title(f"{col} Comparison - {name}")
        plt.legend()
        plt.grid()
        plt.savefig(f"{name}_{col}.png")
        plt.show()

# ================= MAIN =================
def main():

    pow_df = multi_run(run_pow)
    ea_df = multi_run(run_eaadcf)
    btc_df = multi_run(run_bitcoin)

    comparison = pd.DataFrame({
        "PoW": pow_df.mean(),
        "EA-ADCF": ea_df.mean(),
        "Bitcoin": btc_df.mean()
    })

    print("\n=== COMPARISON TABLE ===")
    print(comparison)

    ttest_df = ttest(pow_df, ea_df, btc_df)

    print("\n=== T-TEST RESULTS ===")
    print(ttest_df)

    # SAVE CSV
    pow_df.to_csv(f"pow_{NODE_ID}.csv", index=False)
    ea_df.to_csv(f"ea_{NODE_ID}.csv", index=False)
    btc_df.to_csv(f"btc_{NODE_ID}.csv", index=False)
    comparison.to_csv(f"comparison_{NODE_ID}.csv")
    ttest_df.to_csv(f"ttest_{NODE_ID}.csv")

    plot_all(pow_df, ea_df, btc_df, NODE_ID)

    # SEND
    if not IS_MASTER:
        for peer in PEERS:
            send_message(peer, {
                "type": "result",
                "node": NODE_ID,
                "data": comparison.to_dict(orient="list")  # FIXED CSV ISSUE
            })

    else:
        print("[MASTER] Waiting...")
        time.sleep(10)

        all_data = [comparison]
        with lock:
            all_data.extend(received_results)

        final_df = pd.concat(all_data, ignore_index=True)
        final_df.to_csv("final_comparison.csv")

        print("\n=== FINAL AGGREGATED ===")
        print(final_df)

# ================= START =================
threading.Thread(target=server, daemon=True).start()
main()