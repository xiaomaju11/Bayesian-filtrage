import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Paramètres généraux
# --------------------------
n = 1000

# Génération initiale d'un lot de candidats
X_pool = np.random.uniform(0.0, 1.0, size=n)

def g(x):
    return np.cos(np.pi * x / 2)

# --------------------------
# Acceptation-rejet (version corrigée)
# Objectif : échantillonner une densité cible ∝ g(x), x∈[0,1]
# c≥1 est le facteur d'enveloppe, U~Unif(0,1) et on accepte si U <= g(X)/c
# --------------------------
def tire(X, c, n, batch_size=100000):
    samples = []
    acceptance_flags = []
    accepted = 0
    rng = np.random.default_rng()
    candidates = X
    while accepted < n:
        U = rng.uniform(0.0, 1.0, size=len(candidates))
        ratio = np.clip(g(candidates) / c, 0.0, 1.0)
        mask = U <= ratio
        if np.any(mask):
            samples.append(candidates[mask])
            accepted += mask.sum()
        acceptance_flags.append(mask.astype(np.float64))
        candidates = rng.uniform(0.0, 1.0, size=batch_size)
    proposals = np.concatenate(acceptance_flags)
    cum_accept = np.cumsum(proposals)
    counts = np.arange(1, proposals.size + 1)
    running_mean = cum_accept / counts
    running_var = running_mean * (1 - running_mean) / counts
    Z = np.concatenate(samples)[:n]
    acc_rate = running_mean[-1]
    return Z, acc_rate, running_mean, running_var, cum_accept, counts

# Échantillonnage
c_const = 1.0
Z, acc, running_mean_prop, running_var_prop, accept_counts, proposal_counts = tire(
    X_pool, c_const, n
)

# --------------------------
# Trois estimateurs de la moyenne (avec garde-fous numériques)
# --------------------------
# Remarque : 1 - X**2 devient très petit lorsque X→1, on applique un seuil
den = np.maximum(1 - X_pool**2, 1e-12)
mean1 = (1/n) * np.sum((2 / (3 * den)) * g(X_pool))

mean2 = acc * c_const  # Le taux d'acceptation multiplié par c fournit l'intégrale

mean3 = (1/n) * np.sum(g(X_pool))       # Monte-Carlo direct sous Unif[0,1]

print("mean1 =", mean1, "  mean2 =", mean2, "  mean3 =", mean3,
      "  acc_rate =", acc, "  exact =", 2/np.pi)

# Suivi des moyennes/variances cumulées pour les trois méthodes
weights1 = (2 / (3 * den)) * g(X_pool)
weights3 = g(X_pool)
idx = np.arange(1, n + 1)
cum1 = np.cumsum(weights1)
cum1_sq = np.cumsum(weights1 ** 2)
cum3 = np.cumsum(weights3)
cum3_sq = np.cumsum(weights3 ** 2)
running_mean1 = cum1 / idx
running_mean3 = cum3 / idx
var_samples1 = np.maximum(cum1_sq / idx - running_mean1 ** 2, 0.0)
var_samples3 = np.maximum(cum3_sq / idx - running_mean3 ** 2, 0.0)
running_var1 = var_samples1 / idx
running_var3 = var_samples3 / idx

mask_accept = accept_counts <= n
proposal_counts = proposal_counts[mask_accept]
accept_counts = accept_counts[mask_accept]
running_mean2 = running_mean_prop[mask_accept] * c_const
running_var2 = running_var_prop[mask_accept] * (c_const ** 2)

def decimate(x, y, max_points=2000):
    if y.size <= max_points:
        return x, y
    step = max(1, y.size // max_points)
    return x[::step], y[::step]

x1, y1_mean = decimate(idx, running_mean1)
x1_var, y1_var = decimate(idx, running_var1)
x3, y3_mean = decimate(idx, running_mean3)
x3_var, y3_var = decimate(idx, running_var3)
x2, y2_mean = decimate(accept_counts, running_mean2)
x2_var, y2_var = decimate(accept_counts, running_var2)

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
axes[0].plot(x1, y1_mean, label='Method 1')
axes[0].plot(x2, y2_mean, label='Method 2')
axes[0].plot(x3, y3_mean, label='Method 3')
axes[0].axhline(2/np.pi, color='black', linestyle='--', label='Exact 2/π')
axes[0].set_ylabel('Estimated Mean')
axes[0].set_title('Mean convergence comparison')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(x1_var, y1_var, label='Method 1')
axes[1].plot(x2_var, y2_var, label='Method 2')
axes[1].plot(x3_var, y3_var, label='Method 3')
axes[1].set_xlabel('Number of samples / proposals')
axes[1].set_ylabel('Estimator Variance')
axes[1].set_title('Variance convergence comparison')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('mean_variance_convergence_all_methods.png')
plt.show()
