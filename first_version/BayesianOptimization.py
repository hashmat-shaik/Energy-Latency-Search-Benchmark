import math
import numpy as np

np.random.seed(412007)

#----------------------------------------------------------------------------------
# IMPLEMENTATION OF ENERGY LATENCY FUNCTIONS
#----------------------------------------------------------------------------------

def Latency(x: float, y: float):
    return 80 - 35*x -20*y + 10*x*y

def Energy(x: float, y: float):
    return 100 + 30*(x**2) + 20*(y**2) - 15*x*y

L_max = 50.0
#----------------------------------------------------------------------------------
# IMPLEMENTATION OF OPTIMIZATION FUNCTIONS STARTS
#----------------------------------------------------------------------------------
def normal_pdf(z: float) -> float:
    return (math.exp(-z*z/2))/math.sqrt(2*math.pi)
    
def normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z/math.sqrt(2)))

l: float = 0.3
sigma_f: float = 1.0
def kernel(x1: float, y1: float, x2: float, y2: float):
    d: float = (x2 - x1)**2 + (y2 - y1)**2
    
    return (sigma_f**2) * math.exp(-d/(2*(l**2)))

def covariance_vector(x_star: float, y_star: float) -> np.ndarray:
    k_star: np.ndarray = np.zeros(shape=(len(X),), dtype=np.float64)
    
    for i in range(len(X)):
        k_star[i] = kernel(x_star, y_star, X[i][0], X[i][1])
        
    return k_star

def posterior_mean_energy(x_star: float, y_star: float) -> float:
    k_star: np.ndarray = covariance_vector(x_star, y_star)
    return Y_E_mean + Y_E_std * np.dot(k_star, E_alpha)

def posterior_mean_latency(x_star: float, y_star: float) -> float:
    k_star: np.ndarray = covariance_vector(x_star, y_star)
    return Y_L_mean + Y_L_std * np.dot(k_star, L_alpha)

def posterior_variance(x_star: float, y_star: float) -> float:
    k_star: np.ndarray = covariance_vector(x_star, y_star)
    temp1 = np.linalg.solve(K, k_star)
    k_star_star: float = kernel(x_star, y_star, x_star, y_star)
    
    return k_star_star - float(np.dot(k_star, temp1))

def expected_improvement(x: float, y: float, E_best: float) -> float:
    mu_E = posterior_mean_energy(x, y)
    sigma_sqred = max(0.0, posterior_variance(x, y))
    sigma = Y_E_std * math.sqrt(sigma_sqred)
    
    if sigma == 0:
        return max(0.0, E_best - mu_E)
    
    Z = (E_best - mu_E) / sigma
    
    return (E_best - mu_E) * normal_cdf(Z) + sigma * normal_pdf(Z)

def feasibility_probability(x: float, y: float, L_max: float) -> float:
    mu_L = posterior_mean_latency(x, y)
    sigma_sqred = max(0.0, posterior_variance(x, y))
    sigma = Y_L_std * math.sqrt(sigma_sqred)
    
    if sigma == 0:
        return 1.0 if mu_L <= L_max else 0.0
    
    return normal_cdf((L_max - mu_L) / sigma)

def constrained_expected_improvement(x: float, y: float, E_best: float | None, L_max: float) -> float:
    fp = feasibility_probability(x, y, L_max)
    if E_best is None:
        return fp
    return expected_improvement(x, y, E_best) * fp

#----------------------------------------------------------------------------------
# IMPLEMENTATION OF OPTIMIZATION FUNCTIONS ENDS
#----------------------------------------------------------------------------------

def generate_candidates(n: int) -> np.ndarray:
    return np.random.uniform(0, 1, size=(n, 2))

def select_next_candidate(candidates: np.ndarray, E_best: float | None, L_max: float):
    scores = np.empty(len(candidates))
    
    for j, (x,y) in enumerate(candidates):
        scores[j] = constrained_expected_improvement(x, y, E_best, L_max)
        
    best_index = np.argmax(scores)
    
    return candidates[best_index], scores[best_index]

def build_covariance_matrix(X: np.ndarray) -> np.ndarray:
    n = len(X)
    K = np.empty(shape=(n, n))
    
    for i in range(n):
        for j in range(n):
            K[i][j] = kernel(X[i][0], X[i][1], X[j][0], X[j][1])
            
    return K + 1e-6 * np.eye(n)
    


X:   np.ndarray = np.random.uniform(0, 1, size=(10,2))
Y_E: np.ndarray = np.empty(shape=(10,),    dtype=np.float64)
Y_L: np.ndarray = np.empty(shape=(10,),    dtype=np.float64)
K:   np.ndarray = np.empty(shape=(10, 10), dtype=np.float64)



for i in range(10):
    Y_E[i] = Energy(X[i][0], X[i][1])
    Y_L[i] = Latency(X[i][0], X[i][1])
    
K = build_covariance_matrix(X)

epochs = 20
for i in range(epochs):
    Y_E_mean = np.mean(Y_E)
    Y_E_std = np.std(Y_E) or 1.0
    Y_E_norm = (Y_E - Y_E_mean) / Y_E_std
    
    Y_L_mean = np.mean(Y_L)
    Y_L_std = np.std(Y_L) or 1.0
    Y_L_norm = (Y_L - Y_L_mean) / Y_L_std

    E_alpha = np.linalg.solve(K, Y_E_norm)
    L_alpha = np.linalg.solve(K, Y_L_norm)

    feasible_mask = Y_L <= L_max
    E_best = float(np.min(Y_E[feasible_mask])) if np.any(feasible_mask) else None
    
    candidates = generate_candidates(10000)
    (x, y), score = select_next_candidate(candidates, E_best, L_max)
    
    new_latency = Latency(x, y)
    new_energy = Energy(x, y)
    
    X = np.vstack((X, [x, y]))
    Y_L = np.append(Y_L, new_latency)
    Y_E = np.append(Y_E, new_energy)
    
    K = build_covariance_matrix(X)
    
    feasible_mask = Y_L <= L_max
    best_feasible_E = (
        np.min(Y_E[feasible_mask]) if np.any(feasible_mask) else float("nan")
    )

    print("Iteration:", i + 1)
    print("Selected configuration:", x, y)
    print("Actual energy:", new_energy)
    print("Actual latency:", new_latency)
    print("Best feasible energy so far:", best_feasible_E)