import pandas as pd
import matplotlib.pyplot as plt

csv_path = "/home/vnedungadi/CropBench/outputs/2026-03-02/14-46-12/lightning_logs/version_0/metrics.csv"

df = pd.read_csv(csv_path)

# Keep only rows where metrics are present (Lightning logs lr/metrics on alternating rows)
train = df.dropna(subset=["train_mse"])
val = df.dropna(subset=["val_mse"])

plt.figure(figsize=(6, 4))
plt.plot(train["epoch"], train["train_mse"], label="train_mse")
plt.plot(val["epoch"], val["val_mse"], label="val_mse")

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Training / Validation MSE")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("loss4.png")
