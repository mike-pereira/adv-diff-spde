#%%

import os
gpus = [1]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ','.join(map(str, gpus)))

import torch
import numpy as np
import matplotlib.pyplot as plt	
import nlopt
import sys

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)

from util import *
from prec_chol import *
from lk_func_ha import *



#%% Global parameters

## Passed arguments
usePassedArguments=True

if usePassedArguments:
    ## Number of time steps considered for inference
    Kp=int(sys.argv[1])
    ## Suffix for save
    suffix_save = "Nt_"+str(Kp)
    if len(sys.argv)>2:
        suffix_save=suffix_save+"_"+sys.argv[2]
    ## Number of observations
    n_obs = int(sys.argv[3])
else:
    ## Number of time steps considered for inference
    Kp=5
    ## Suffix for save
    suffix_save = "Nt_"+str(Kp)
    ## Number of observations
    n_obs=5000

suffix_save=suffix_save+"_"+str(n_obs)
print("Passed arguments: ", [Kp,suffix_save,n_obs])


## Standard deviation of easurement error
tau=0.05

## Maximal number of iterations of optim
nb_iter_max=5000

## Parmeters from stationary model
fname_init="optim_res_Nt_10_ha_5000.csv"
if fname_init is None:
    ## Initial guess
    param_try = [1]*7
else:
    param_diff=np.loadtxt(fname_init,skiprows=0,delimiter=',')[0]
    if(len(param_diff)==7):
        param_try = param_diff
    else:
        param_try = np.array(list(param_diff[:2])+[1]+list(param_diff[2:]))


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

## Indices of observations
ind_obs_seed=45
ind_obs_fname="ind_obs_"+str(n_obs)+"_seed_"+str(ind_obs_seed)+".csv"
ind_obs=np.loadtxt(ind_obs_fname).astype(int)
print("Obs:",ind_obs[:3],"...",ind_obs[-3:])
N_spat_obs=len(ind_obs)

## A matrix
A_sparse=torch.sparse_coo_tensor(np.c_[(np.array(ind_obs),np.array(range(N_spat_obs)))].transpose(), ## corrige errerur -1
                          [1]*N_spat_obs, (N, N_spat_obs), dtype=torch.float64)
AAT=torch.sparse_coo_tensor(np.c_[(ind_obs,ind_obs)].transpose(),
                          [1]*N_spat_obs, (N, N), dtype=torch.float64)


## Vector of observations
z_dat=torch.sparse.mm(A_sparse.T,torch.tensor(data,dtype=A_sparse.dtype)).T
z_dat=z_dat[:(Kp+1)]
z_dat=z_dat.flatten(0)

## Inverse of variance of measurement noise
taum2=1/tau**2

# %%

## Time scaling
δt = 0.25

## Hutchinson seed
seed=42

def sp(theta):
    return theta

def transfo_param(theta):

    ## Covariance parameters
    κ = 10*sp(theta[0])
    c = 1000*sp(theta[1])
    scaleAdv = 1000*sp(theta[2])
    s = 10*sp(theta[3])
    sigma_n=sp(theta[4])*np.sqrt(δt/(c/1000))
    taum2=100*theta[5]
    s0 = 10*sp(theta[6])
    return κ,c,scaleAdv,s,sigma_n,taum2,s0


# Objective function: wrapper for the log-likelihood
def eval_fn(theta):
    
    
    κ,c,scaleAdv,s,sigma_n,taum2,s0 = transfo_param(theta)
    extra1=1
    
    gamma_list = build_list_gamma(R_sparse,B_sparseb,Cmh_sparse,scaleAdv,κ,δt/c,extra1*δt/c)
    Qnoise= (1.0/(sigma_n**2)) * build_fdt_m2(R_sparse,s)
    Qinit = build_fdt_m2(R_sparse,s0)

    QpAAT=build_QpAAT(A_sparse,AAT,taum2,Ch_sparse, Qinit,Qnoise,*gamma_list)
    val=eval_lk_missing(QpAAT,z_dat,seed)
    
    print("Evaluating at ", theta, " -> f = ", val)
    
    return val.item() if isinstance(val, torch.Tensor) else val #  loglikehood

def objective(x, grad):
    return eval_fn(x)

#%% Run Optim

# Create NLopt optimizer (LN_NELDERMEAD)
opt = nlopt.opt(nlopt.LN_BOBYQA, len(param_try))
opt.set_lower_bounds([1e-6]*len(param_try))
opt.set_upper_bounds([1e4]*len(param_try))
opt.set_xtol_rel(1e-6)
opt.set_maxeval(nb_iter_max)  # limit to function evaluations
opt.set_max_objective(objective)

# Run optimization
max_x = opt.optimize(param_try)
maxf = opt.last_optimum_value()
ret = opt.last_optimize_result()
numevals = opt.get_numevals()
print(f"got {maxf} at {max_x} after {numevals} iterations (returned {ret})")

#%% Save result

np.savetxt("optim_res_"+suffix_save+".csv",
           np.c_[max_x,transfo_param(max_x)].transpose(),
            delimiter=",")





# %%
