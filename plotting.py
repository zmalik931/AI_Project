import matplotlib.pyplot as plt

# Parameter counts
models = ["CNN", "LSTM", "BEATs"]
params = [0, 688_514, 88_000_000]

# Convert to millions for readability
params_millions = [p / 1_000_000 for p in params]

plt.figure(figsize=(8, 5))
plt.bar(models, params_millions)

# Labeling
plt.title("Model Parameter Comparison")
plt.ylabel("Parameters (Millions)")
plt.xlabel("Models")

# Add values above bars
for i, v in enumerate(params_millions):
    plt.text(i, v + 1, f"{v:.2f}M", ha='center', fontsize=10)

plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()

# Save the figure
plt.savefig("model_parameters.png", dpi=300)
plt.show()
