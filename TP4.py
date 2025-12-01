from scipy.io import loadmat
import matplotlib.pyplot as plt
import numpy as np

# Chargement et prétraitement de la carte (inchangé)
data = loadmat('carte_centreMetres.mat')
h_data = data['h_MNT']
x_data = data['x_MNT'] / 1000
y_data = data['y_MNT'] / 1000
x_mask = (x_data <= 210) & (x_data >= 130)
y_mask = (y_data <= 210) & (y_data >= 130)
h_filtered = h_data[np.ix_(np.where(y_mask)[1], np.where(x_mask)[1])]
X, Y = np.meshgrid(x_data[x_mask], y_data[y_mask])
plt.pcolormesh(X, Y, h_filtered, cmap='viridis', shading='auto')
plt.colorbar(label='Height')
plt.xlabel('km')
plt.ylabel('km')
plt.gca().invert_yaxis()
plt.savefig('map_plot.png')


def get_hight(x, y, x_data=X, y_data=Y, h_data=h_filtered):
    """Renvoie la hauteur du MNT la plus proche de (x, y) (km)."""
    x = np.asarray(x)
    y = np.asarray(y)
    ix = np.clip(np.searchsorted(x_data[0], x) - 1, 0, h_data.shape[1] - 1)
    iy = np.clip(np.searchsorted(y_data[:, 0], y) - 1, 0, h_data.shape[0] - 1)
    return h_data[iy, ix]


dt = 1.0
NbPart = 5000
phi = np.array(
    [
        [1, 0, 0, dt, 0, 0],
        [0, 1, 0, 0, dt, 0],
        [0, 0, 1, 0, 0, dt],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ],
    dtype=float,
)
X_filt = []
Y_filt = []
W = []

VitAvion = 300 * 1000 / 3600
CapAvion = 45 * np.pi / 180
Etat_intial = np.array(
    [150000, 150000, 800, VitAvion * np.cos(CapAvion), VitAvion * np.sin(CapAvion), 0.0]
)
longueur_traj = 60 * 1000
CoefResampling = 0.4
ChoixNoyau = 2
CoefHopt = 0.4
A = (4 / 2 + 6) ** (1 / (4 + 6))
h_opt = CoefHopt * A * NbPart ** (-1 / (4 + 6))
nb_steps = int(longueur_traj / (VitAvion * dt))
Y_actual = np.zeros(nb_steps)
bruit_y = 30
et_x = 3000  # m
et_y = 3000  # m
et_z = 500  # m
et_vx = 5  # m/s
et_vy = 5  # m/s
et_vz = 5  # m/s
sigmas = np.array([et_x, et_y, et_z, et_vx, et_vy, et_vz], dtype=float)

X_intial = np.random.randn(NbPart, 6) * sigmas + Etat_intial
etat_modele = Etat_intial.copy()
X_verite = np.zeros((nb_steps, 6))
for t in range(nb_steps):
    etat_modele[0] += etat_modele[3] * dt
    etat_modele[1] += etat_modele[4] * dt
    X_verite[t] = etat_modele
    Y_actual[t] = (
        etat_modele[2]
        - get_hight(etat_modele[0] / 1000, etat_modele[1] / 1000)
        + np.random.randn() * bruit_y
    )

X_filt.append(X_intial.mean(axis=0))
W_intial = np.full(NbPart, 1.0 / NbPart)
W.append(W_intial)
Y_filt.append(Y_actual[0] + np.random.randn() * bruit_y)

for t in range(nb_steps - 1):
    X_intial = X_intial @ phi.T
    terrain_part = get_hight(X_intial[:, 0] / 1000, X_intial[:, 1] / 1000)
    innovation = Y_actual[t + 1] - (X_intial[:, 2] - terrain_part)
    W_temp = W[-1] * np.exp(-0.5 * (innovation / bruit_y) ** 2)
    somme = W_temp.sum()
    if somme == 0:
        W_temp[:] = 1.0 / NbPart
    else:
        W_temp /= somme
    Neff = 1.0 / np.sum(W_temp ** 2)
    if Neff < NbPart * CoefResampling:
        epsilon = np.random.randn(NbPart, 6)
        cov = np.cov(X_intial, rowvar=False) + 1e-6 * np.eye(6)
        L = np.linalg.cholesky(cov)
        cumulative = np.cumsum(W_temp)
        cumulative[-1] = 1.0
        pas = 1.0 / NbPart
        positions = pas * (np.arange(NbPart) + np.random.rand())
        indexes = np.searchsorted(cumulative, positions)
        X_intial = X_intial[indexes] + h_opt * (epsilon @ L.T)
        W_temp = np.full(NbPart, 1.0 / NbPart)
    W.append(W_temp)
    X_est = np.average(X_intial, axis=0, weights=W_temp)
    X_filt.append(X_est)
    if t < nb_steps - 2:
        Y_filt.append(
            X_est[2] - get_hight(X_est[0] / 1000, X_est[1] / 1000)
        )

X_filt = np.vstack(X_filt)
Y_filt = X_filt[:, 2] - get_hight(X_filt[:, 0] / 1000, X_filt[:, 1] / 1000)
pos_error = X_filt[:, 0:2] - X_verite[:, 0:2]
vel_error = X_filt[:, 3:5] - X_verite[:, 3:5]

fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
axes[0].plot(Y_actual, label='True Altitude', color='blue')
axes[0].plot(Y_filt, label='Filtered Altitude', color='red', linestyle='--')
axes[0].set_ylabel('Altitude (m)')
axes[0].set_title('Altitude Comparison')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(pos_error[:, 0], label='Δx', color='purple')
axes[1].plot(pos_error[:, 1], label='Δy', color='orange')
axes[1].set_ylabel('Position Error (m)')
axes[1].set_title('Position Error (x, y)')
axes[1].legend()
axes[1].grid(True)

axes[2].plot(vel_error[:, 0], label='Δvx', color='green')
axes[2].plot(vel_error[:, 1], label='Δvy', color='brown')
axes[2].set_ylabel('Velocity Error (m/s)')
axes[2].set_xlabel('Time Step')
axes[2].set_title('Velocity Error (vx, vy)')
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.savefig('altitude_position_velocity_comparison.png')
plt.show()
