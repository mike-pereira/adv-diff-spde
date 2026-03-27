#%%

import os
gpus = [1]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ','.join(map(str, gpus)))

import torch
import numpy as np
import matplotlib.pyplot as plt	

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)

from util import *
from lk_func_ha import *
from plot_sphere import *
from prec_krig_cond import *
from prec_sim import *

fld_export="export/"
def export_csv(z,name):
    np.savetxt(fld_export+name,z.cpu().numpy())


#%% Parameters

suffix_save="Nt_10_lk_cond_10_last"
opt_params=np.loadtxt("optim_res_"+suffix_save+".csv", delimiter=",")[1]
Kp=int(suffix_save.split("_")[1])
κ,c,scaleAdv,s,sigma_n =opt_params
taum2=1000

#%%

## Time steps
Kp=10

## Time scaling
δt = 0.25
## Hutchinson seed
seed=42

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

#%% Load Data

## Load full data
data=np.loadtxt("data/val_2024_nodes_aod550_7_nd.txt",skiprows=0,delimiter=',') 

## Transform data
data=(data**(0.15) -1)/0.15
data=(data -data.mean())/data.std()
z_full=data[:,:(Kp+1)].flatten('F')

## Initial condition
z0=data[:,0]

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
z_dat=torch.sparse.mm(A_sparse.T,torch.tensor(data[:,1:],dtype=A_sparse.dtype)).T
z_dat=z_dat[:(Kdat+1)]
z_dat=z_dat.flatten(0)


# #%%  Prepare kriging
# QpAAT=build_Qkrig(A_sparse,AAT,taum2,Ch_sparse,Qnoise,*gamma_list)

# # %% Kriging
# dat_krig=QpAAT.kriging(z0,z_dat,tol=1e-6,nbiter_max=50)
# dat_krig=torch.cat([torch.tensor(z0,dtype=dat_krig.dtype,device=dat_krig.device),dat_krig])

# #%%

# # plot_sim_sphere(dat_krig.cpu(),nodeMat,triMat)

# export_csv(dat_krig,"krig_"+suffix_save+".csv")
# np.savetxt(fld_export+"data_krig_"+suffix_save+".csv",data[:,:Kp].flatten())


#%%

def krig_extrapo(z0,Ch_sparse,Cmh_sparse,lu_gamma_list):
    Kp=len(lu_gamma_list)
    N=Cmh_sparse.shape[0]
    xx = torch.randn((Kp+1,N),dtype=torch.float64)
    xx[0]= Ch_sparse @ torch.tensor(z0,dtype=torch.float64)
    for i in range(Kp):
        xx[i+1] = solve_gamma(lu_gamma_list[i],xx[i])
    zz=(Cmh_sparse @ xx.T).T
    return zz.flatten()


Kstart=Kp
z_start=data[:,Kp]

Ke=5

## Advection matrices
Bb = [np.loadtxt(f"matrices_csv/B_{i}.csv",skiprows=1,delimiter=',') for i in range(Kp+1,Kp+1+Ke)]
B_sparseb = [torch.sparse_coo_tensor((Bb[i][:,:2].astype(int)-1).transpose(), Bb[i][:,-1], (N, N), dtype=torch.float64) for i in range(len(Bb))]

## Compute list of Gamma matrices
gamma_list_e = build_list_gamma(R_sparse,B_sparseb,Cmh_sparse,scaleAdv,κ,δt/c,δt/c)
lu_gamma_list_e=[splu(torch_sparse_to_scipy(Gamma)) for Gamma in gamma_list_e]

## Make kriging
krig_extra=krig_extrapo(z_start,Ch_sparse,Cmh_sparse,lu_gamma_list_e)

#%%

data_extra=z_full=data[:,(Kp+1):(Kp+1+Ke)].flatten('F')

export_csv(krig_extra,"krig_extra_"+suffix_save+".csv")
np.savetxt(fld_export+"data_krig_extra_"+suffix_save+".csv",data[:,(Kp):(Kp+Ke+1)].flatten())

