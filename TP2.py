import numpy as np
import matplotlib.pyplot as plt

delta=1
c=2
k=200
gamma=1
linear=True

F = np.array([
    [1, delta, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, delta],
    [0, 0, 0, 1]
], dtype=float)

G = np.array([
    [(delta**2)/2, 0],
    [delta, 0],
    [0, (delta**2)/2],
    [0, delta]
], dtype=float)

H = np.array([[1,0,0,0],
              [0,0,1,0]], dtype=float)

mu = np.array([0.0, 0.0])
Sigma = np.array([[1.0, 0.0],
                  [0.0, 1.0]], dtype=float)

W = np.random.multivariate_normal(mu, Sigma, k)
if linear==True:  # (k,2)
    Sigma_v = gamma*np.array([[100**2, 0.0], [0.0, 100**2]], float)
else:
    # 将角度观测噪声改为“弧度”尺度的小方差，避免 EKF 创新项爆炸
    ang_std = 5*np.pi/180  # 5°
    Sigma_v = gamma*np.array([[10.0**2, 0.0],
                              [0.0, ang_std**2]], float)
V = np.random.multivariate_normal(mu, Sigma_v, k)  # (k,2)

def angle_wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def h(X):
    return np.array([
        np.sqrt(X[0]**2 + X[2]**2),
        np.arctan2(X[2], X[0])
    ])

def h_grad(X):
    J = np.zeros((2, 4))
    x0, x2 = X[0], X[2]
    denom = np.sqrt(x0**2 + x2**2) + 1e-12
    denom2 = x0**2 + x2**2 + 1e-12
    J[0, 0] = x0 / denom
    J[0, 2] = x2 / denom
    J[1, 0] = -x2 / denom2
    J[1, 2] =  x0 / denom2
    return J

def simu(x_0,P_0,k,c,linear=True):
    X = np.zeros((4, k))
    Y = np.zeros((2, k))
    X[:,0] = np.random.multivariate_normal(x_0, P_0)
    if linear:
        Y[:,0] = H @ X[:,0] + V[0]
    else:
        y0 = h(X[:,0]) + V[0]
        y0[1] = angle_wrap(y0[1])
        Y[:,0] = y0
    for i in range(1,k):
        X[:,i] = F @ X[:,i-1] + c*(G @ W[i])
        if linear==False:
            yi = h(X[:,i]) + V[i]
            yi[1] = angle_wrap(yi[1])
            Y[:,i] = yi
        else:
            Y[:,i] = H @ X[:,i] + V[i]
    return X,Y

x_0 = np.array([5000.,-20.,5000.,20.])
P_0 = np.diag([2000**2, 20**2, 2000**2, 20**2]).astype(float)

X,Y = simu(x_0,P_0,k,c,linear=linear)

def plot_trajectory(X, Y, linear=True):
    plt.figure(figsize=(7, 7))
    plt.plot(X[0, :], X[2, :], label='True trajectory (X)', linewidth=2)
    if linear:
        plt.scatter(Y[0, :], Y[1, :],
                    label='Observations (Y - linear)',
                    s=15, alpha=0.7)
    else:
        Yx = Y[0, :] * np.cos(Y[1, :])
        Yy = Y[0, :] * np.sin(Y[1, :])
        plt.scatter(Yx, Yy,
                    label='Observations (Y - polar→cartesian)',
                    s=15, alpha=0.7)
    plt.xlabel('x position')
    plt.ylabel('y position')
    plt.title('True vs Observed Trajectory')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.show()

plot_trajectory(X, Y, linear=linear)

def kalman(Y, x_0, P_0, c, linear=True):
    k = Y.shape[1]
    X_predict = np.zeros((4, k))
    X_Kalman  = np.zeros((4, k))
    P_predict = np.zeros((k, 4, 4))
    P_kalman  = np.zeros((k, 4, 4))

    X_Kalman[:, 0] = x_0
    P_kalman[0]    = P_0

    Q_base = (G @ Sigma @ G.T)
    Q  = (c**2) * Q_base + 1e-6*np.eye(4)
    I4 = np.eye(4)

    for i in range(1, k):
        # 预测
        X_predict[:, i] = F @ X_Kalman[:, i-1]
        P_predict[i]    = F @ P_kalman[i-1] @ F.T + Q

        if linear:
            S   = H @ P_predict[i] @ H.T + Sigma_v                  # (2,2)
            PHt = P_predict[i] @ H.T                                # (4,2)
            K   = np.linalg.solve(S, PHt.T).T                       # (4,2)  ← 修正维度
            yk  = Y[:, i] - H @ X_predict[:, i]
            I_KH = I4 - K @ H
            P_kalman[i] = I_KH @ P_predict[i] @ I_KH.T + K @ Sigma_v @ K.T
        else:
            Hx  = h_grad(X_predict[:, i])                           # (2,4)
            S   = Hx @ P_predict[i] @ Hx.T + Sigma_v                # (2,2)
            PHt = P_predict[i] @ Hx.T                               # (4,2)
            K   = np.linalg.solve(S, PHt.T).T                       # (4,2)  ← 修正维度
            innov = Y[:, i] - h(X_predict[:, i])
            innov[1] = angle_wrap(innov[1])
            yk = innov
            I_KH = I4 - K @ Hx
            P_kalman[i] = I_KH @ P_predict[i] @ I_KH.T + K @ Sigma_v @ K.T

        X_Kalman[:, i] = X_predict[:, i] + K @ yk

        # 对称化与对角裁剪
        P_kalman[i] = 0.5*(P_kalman[i] + P_kalman[i].T)
        np.fill_diagonal(P_kalman[i], np.clip(np.diag(P_kalman[i]), 1e-12, None))

    return X_Kalman, P_kalman


X_kalman, P_kalman = kalman(Y, x_0, P_0, c, linear=linear)

t = np.arange(k)
plt.figure(figsize=(12, 8))
titles = ['x₁: position (X-direction)',
          'x₂: velocity (X-direction)',
          'x₃: position (Y-direction)',
          'x₄: velocity (Y-direction)']

for i in range(4):
    plt.subplot(2, 2, i+1)
    plt.plot(t, X[i, :], label='True value')
    plt.plot(t, X_kalman[i, :], label='Kalman estimate', linestyle='--')
    plt.fill_between(t,
                     X_kalman[i, :] - 2*np.sqrt(P_kalman[:, i, i]),
                     X_kalman[i, :] + 2*np.sqrt(P_kalman[:, i, i]),
                     alpha=0.2, label='±2σ interval')
    plt.title(titles[i])
    plt.xlabel('Time step'); plt.ylabel(f'x{i+1}')
    plt.legend(); plt.grid(True)

plt.tight_layout()
plt.show()
