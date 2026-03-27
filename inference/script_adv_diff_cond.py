#%%

import os
gpus = [0]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ','.join(map(str, gpus)))

import torch
import numpy as np
import random
import matplotlib.pyplot as plt	
import nlopt
import sys

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)

from util import *
from lk_func_ha import *



#%% Global parameters

## Passed arguments
usePassedArguments=True
print("Passed arguments: ", sys.argv)

if usePassedArguments:
    ## Number of time steps considered for inference
    Kp=int(sys.argv[1])
    ## Suffix for save
    suffix_save = "Nt_"+str(Kp)
    if len(sys.argv)>2:
        suffix_save=suffix_save+"_"+sys.argv[2]
else:
    ## Number of time steps considered for inference
    Kp=10
    ## Suffix for save
    suffix_save = "test_Nt_"+str(Kp)

## Maximal number of iterations of optim
nb_iter_max=1000

#%% Load matrices R, Cmh and list of B

## Stiffness
R=np.loadtxt("matrices_csv/R.csv",skiprows=1,delimiter=',')
## Mesh size
N=int(R[:,:2].max())

## Convert to sparse tensor
R_sparse = torch.sparse_coo_tensor((R[:,:2].astype(int)-1).transpose(), R[:,-1], (N, N), dtype=torch.float64)

## Mass
Cmh=np.loadtxt("matrices_csv/Cmh.csv",skiprows=1,delimiter=',')
Cmh_sparse = torch.sparse_coo_tensor((Cmh[:,:2].astype(int)-1).transpose(), Cmh[:,-1], (N, N), dtype=torch.float64)
Ch_sparse = torch.sparse_coo_tensor((Cmh[:,:2].astype(int)-1).transpose(), 1/Cmh[:,-1], (N, N), dtype=torch.float64)

## Advection matrices
Bb = [np.loadtxt(f"matrices_csv/B_{i}.csv",skiprows=1,delimiter=',') for i in range(1,Kp+1)]
B_sparseb = [torch.sparse_coo_tensor((Bb[i][:,:2].astype(int)-1).transpose(), Bb[i][:,-1], (N, N), dtype=torch.float64) for i in range(Kp)]



#%% Load Data

## Load full data
data=np.loadtxt("data/val_2024_nodes_aod550_7_nd.txt",skiprows=0,delimiter=',') 

## Transform data
data=(data**(0.15) -1)/0.15
data=(data -data.mean())/data.std()
z_full=data[:,:(Kp+1)].flatten('F')

## Extract all but first time step
z_cond=z_full[N:]
## Extract first time step
z0=z_cond*0
z0[:N]=z_full[:N]

# %%

## Hutchinson seed
seed=42

def sp(theta):
    return theta

def transfo_param(theta):
    δt=0.25
    ## Covariance parameters
    κ = 10*sp(theta[0])
    c = 1000*sp(theta[1])
    scaleAdv = 1000*sp(theta[2])
    s = 10*sp(theta[3])
    if len(theta) == 5:
        sigma_n = sp(theta[4])*np.sqrt(δt/(c/1000))
        return κ,c,scaleAdv,s,sigma_n
    else:
        return κ,c,scaleAdv,s



# Objective function: wrapper for the log-likelihood
def eval_fn(theta):
    param=transfo_param(theta)
    val, all_params = eval_lk_cond_bis(param,z0,z_cond,R_sparse,Cmh_sparse,Ch_sparse,B_sparseb,seed=seed)
    print("Evaluating at ", theta, " -> f = ", val) 
    return val.item() if isinstance(val, torch.Tensor) else val #  loglikehood

def objective(x, grad):
    return eval_fn(x)

#%% Run Optim

## Initial guess
param_try = [1]*5

# Create NLopt optimizer (LN_NELDERMEAD)
opt = nlopt.opt(nlopt.LN_NELDERMEAD, len(param_try))
#opt.set_lower_bounds([1e-6]*len(param_try))
bd=[1e-6]*len(param_try)
opt.set_lower_bounds(bd)
opt.set_upper_bounds([1e4]*len(param_try))
opt.set_xtol_rel(1e-6)
opt.set_ftol_rel(1e-5)

opt.set_maxeval(nb_iter_max)  # limit to function evaluations
opt.set_max_objective(objective)

# Run optimization
max_x = opt.optimize(param_try)
maxf = opt.last_optimum_value()
ret = opt.last_optimize_result()
numevals = opt.get_numevals()
print(f"got {maxf} at {max_x} after {numevals} iterations (returned {ret})")

#%% Save result

param=transfo_param(max_x)
if len(param) == 0:
    val, all_params = eval_lk_cond(param,z0,z_cond,R_sparse,Cmh_sparse,Ch_sparse,B_sparseb,seed=seed)
    max_x_bis=np.zeros(len(all_params))
    max_x_bis[:len(max_x)]=max_x
else:
    max_x_bis=max_x
    all_params=param

np.savetxt("optim_res_"+suffix_save+".csv",
           np.c_[max_x_bis,all_params].transpose(),
            delimiter=",")




# %%
