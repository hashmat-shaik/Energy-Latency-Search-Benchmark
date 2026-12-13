import random
import numpy as np

random.seed(42)

def Latency(x: float, y: float):
    return 80 - 35*x -20*y + 10*x*y

def Energy(x: float, y: float):
    return 100 + 30*(x**2) + 20*(y**2) - 15*x*y

def Random_Search(cost: int, Lmax: float) -> tuple[float, float, float, float]:
    
    best = (float("inf"), float("inf"), -1, -1)
    
    for _ in range(cost):
        px = random.uniform(0, 1)
        py = random.uniform(0, 1)
        
        pL = Latency(px,py)
        pE = Energy(px,py)
        
        if pL <= Lmax and pE < best[1]:
                best = (pL, pE, px, py)
            
    
    return best

def Grid_Search(row: int, col: int, Lmax: float) -> tuple[float, float, float, float]:
    
    row_borders = np.linspace(0, 1, num=row + 1)
    col_borders = np.linspace(0, 1, num=col + 1)
    
    best = (float("inf"), float("inf"), -1, -1)
    
    for i in range(len(row_borders) - 1):
        row_mid_point = (row_borders[i] + row_borders[i + 1]) / 2
        
        for j in range(len(col_borders) - 1):
            col_mid_point = (col_borders[j] + col_borders[j + 1]) / 2
            pL = Latency(row_mid_point,col_mid_point)
            pE = Energy(row_mid_point,col_mid_point)
                    
            if pL <= Lmax and pE < best[1]:
                    best = (pL, pE, row_mid_point, col_mid_point)
            
        
        
            
    
    return best
            
            

L, E, x, y = Random_Search(25, 100)
print("Random Search best ({:.2f},{:.2f}): E = {:.2f}, L = {:.2f}".format(x, y, E, L))

L, E, x, y = Grid_Search(5, 5, 100)
print("Grid Search best ({:.2f},{:.2f}): E = {:.2f}, L = {:.2f}".format(x, y, E, L))
