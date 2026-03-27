#%%

import os
gpus = [0]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ','.join(map(str, gpus)))

import torch
import numpy as np
import matplotlib.pyplot as plt	

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)

from util import *
from prec_chol import *
from lk_func import *
from prec_krig_cond import *
from prec_sim import sim_func_cond

import sys

    

#%%

suffix_save=sys.argv[1]
print("Argument : ",suffix_save)

fld_export="export/"
def export_csv(z,name):
    np.savetxt(fld_export+name,z.cpu().numpy())

#%% Extract Parameters

## Time scaling
δt = 0.25

## Parameters
opt_params=np.loadtxt("optim_res_"+suffix_save+".csv", delimiter=",")[1]
κ,c,scaleAdv,s,sigma_n,taum2,s0=opt_params

## Total number of time steps
Kp=15

# Number of simulations
nsim=50

# Kriging parameters
tol_krig=1e-4
max_iter_krig=500

#%% Load mesh

## Sphere Mesh
nodeMat=np.loadtxt("data/mesh/coords3D.txt",skiprows=0,delimiter='\t')
triMat=np.loadtxt("data/mesh/ind.txt",skiprows=0,delimiter='\t')-1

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

## Compute list of Gamma matrices
gamma_list = build_list_gamma(R_sparse,B_sparseb,Cmh_sparse,scaleAdv,κ,δt/c,δt/c)


# %% Compute precision matrices

Qnoise= (1.0/(sigma_n**2)) * build_fdt_m2(R_sparse,s)
Qnoise_half= (1.0/(sigma_n)) * build_fdt_m1(R_sparse,s)

#%% Prepare matrices for simulation
Qnoise_half_mat, Qnoise_half_chol = prepare_precond_solve(Qnoise_half,True)
lu_gamma_list=[splu(torch_sparse_to_scipy(Gamma)) for Gamma in gamma_list[:Kp]]

#%% Load Data

## Load full data
data=np.loadtxt("data/val_2024_nodes_aod550_7_nd.txt",skiprows=0,delimiter=',') 

## Transform data
data=(data**(0.15) -1)/0.15
data=(data -data.mean())/data.std()
z_full=data[:,:(Kp+1)].flatten('F')

## Indices of observations
ind_obs_seed=45
n_obs=5000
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
Kdat=Kp-1
z0=data[:,0]
z_dat=torch.sparse.mm(A_sparse.T,torch.tensor(data[:,1:],dtype=A_sparse.dtype)).T
z_dat=z_dat[:(Kdat+1)]
z_dat=z_dat.flatten(0)


#%% Kriging with all data

print("Kriging all")

## Vector of observations
Kdat=Kp-1
z_dat=torch.sparse.mm(A_sparse.T,torch.tensor(data[:,1:],dtype=A_sparse.dtype)).T
z_dat=z_dat[:(Kdat+1)]
z_dat=z_dat.flatten(0)


## Prepare kriging
QpAAT=build_Qkrig(A_sparse,AAT,taum2,Ch_sparse,Qnoise,*gamma_list,Kdat=Kdat)

## Kriging
dat_krig=QpAAT.kriging(z0,z_dat,tol=tol_krig,nbiter_max=max_iter_krig,verbose=False)
dat_krig=torch.cat([torch.tensor(z0,dtype=dat_krig.dtype,device=dat_krig.device),dat_krig])
export_csv(dat_krig,"krig_all_"+suffix_save+".csv")

sim_cond=torch.zeros((nsim,dat_krig.shape[0]))
for i in range(nsim):
    print("Simulation ",i+1, "/",nsim)
    z_sim=sim_func_cond(z0,Ch_sparse,Cmh_sparse,
                    Qnoise_half_chol,δt/c,lu_gamma_list)
    z_dat_sim = z_sim.reshape((Kdat+1+1),-1)
    z_dat_sim=z_dat_sim[:,ind_obs]
    z_dat_sim=z_dat_sim.reshape(-1)
    sim_krig=QpAAT.kriging(z_dat_sim,tol=tol_krig,nbiter_max=max_iter_krig,verbose=False)
    sim_cond[i] = dat_krig + z_sim-sim_krig

cond_std=sim_cond.std(0)
export_csv(cond_std,"cond_std_all_"+suffix_save+".csv")
export_csv(z_sim,"sim_non_cond_"+suffix_save+".csv")

# %%

print("Kriging part")

## Vector of observations
Kdat=Kp-1-5
z_dat=torch.sparse.mm(A_sparse.T,torch.tensor(data[:,1:],dtype=A_sparse.dtype)).T
z_dat=z_dat[:(Kdat+1)]
z_dat=z_dat.flatten(0)

## Prepare kriging
QpAAT=build_Qkrig(A_sparse,AAT,taum2,Ch_sparse,Qnoise,*gamma_list,Kdat=Kdat)

## Kriging
dat_krig=QpAAT.kriging(z0,z_dat,tol=tol_krig,nbiter_max=max_iter_krig,verbose=False,Kdat=Kdat)
dat_krig=torch.cat([torch.tensor(z0,dtype=dat_krig.dtype,device=dat_krig.device),dat_krig])
export_csv(dat_krig,"krig_part_"+suffix_save+".csv")

sim_cond=torch.zeros((nsim,dat_krig.shape[0]))
for i in range(nsim):
    print("Simulation ",i+1, "/",nsim)
    z_sim=sim_func_cond(z0,Ch_sparse,Cmh_sparse,
                        Qnoise_half_chol,δt/c,lu_gamma_list)
    z_dat_sim = z_sim.reshape((Kp+1),-1)
    z_dat_sim=z_dat_sim[:(Kdat+1+1),ind_obs]
    z_dat_sim=z_dat_sim.reshape(-1)
    sim_krig=QpAAT.kriging(z_dat_sim,tol=tol_krig,nbiter_max=max_iter_krig,verbose=False)
    sim_cond[i] = dat_krig + z_sim-sim_krig

cond_std=sim_cond.std(0)
export_csv(cond_std,"cond_std_part_"+suffix_save+".csv")
