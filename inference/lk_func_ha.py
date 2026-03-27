#%%

import torch

from util import *


#%%
def eval_lk_missing(QpAAT,U,seed=None):
    n_obs=U.shape[0]
    ls=50
    ns=30
    val=-QpAAT.taum2*torch.sum(U**2)
    Ukrig=QpAAT.kriging(U,verbose=False)
    val=val+QpAAT.taum2 * torch.sum(Ukrig * QpAAT.D_A._matmul(U)) 
    ## Ajouter logdet
    val = val+QpAAT.Q.logdet(seed=seed, lanczos_steps=ls, num_samples=ns)-QpAAT.logdet(seed=seed, lanczos_steps=ls, num_samples=ns)
    val = val +torch.log(QpAAT.taum2)*n_obs
    return val
    
#%%

def eval_lk_cond(param,z0,z_cond,R,Cmh,Ch,B,
                 lanczos_steps=50, num_samples=30,seed=42):

    # ## Covariance parameters
    if len(param) == 5:
        κ,c,scaleAdv,s,sigma_n = param
        estim_sigma_n = True
    else:
        κ,c,scaleAdv,s = param
        sigma_n=1.0
        estim_sigma_n = False
    
    δt=0.25
    
    ## Noise coloring
    fdt_m1 = (1.0/sigma_n)*build_fdt_m1(R,s)
    # fdt_m1 = (1.0/sigma_n)*build_fdt_m1(R,s)*(1/tau_calc(s,1.0))
    fdtR_m1_op = SparseLinearOperator(fdt_m1)
    logdet_fdt_m1_R = fdtR_m1_op.logdet(lanczos_steps, num_samples,seed)
    
    ## Creation of gamma with scaleAdv
    Gamma_list = build_list_gamma(R,B,Cmh,scaleAdv,κ,δt/c,δt/c)
    K=len(Gamma_list)
    
    ## Create the vector of linearOperatos of Gamma^TGamma and compute its logdet in parallel
    logdet_gammat_gamma=[]
    for i in range(len(Gamma_list)):
        gammat_gamma_i = torch.sparse.mm((Gamma_list[i]).transpose(0, 1), (Gamma_list[i]))
        gammat_gamma_op_i = SparseLinearOperator(gammat_gamma_i)
        logdet_gammat_gamma.append(gammat_gamma_op_i.logdet(lanczos_steps, num_samples,seed))
    logdet_gamma_tot = sum(logdet_gammat_gamma)
    
    
    ## Create L, DZ and DX
    L = build_Lop_all(*Gamma_list)
    DX = build_D1op(fdt_m1,K-1)
    DCh = build_D1op(Ch,K-1)

    ## Compute quadratic form as norm^2 of Q^(1/2)z
    z_torch  = torch.tensor(z_cond,dtype=torch.float64)
    x_1 = DCh._matmul(z_torch)
    z_torch_0  = torch.tensor(z0,dtype=torch.float64)
    x_10 = DCh._matmul(z_torch_0)
    x_2 = L._matmul(x_1)-x_10
    quad = torch.norm(DX._matmul(x_2),p=2).pow(2)
    
    # Profile likelihood for sigma_n
    if estim_sigma_n:
        val= -quad + logdet_gamma_tot + 2*K*logdet_fdt_m1_R
    else:
        N=Ch.shape[0]
        sigma_n2 = quad/(K*N)
        val= -K*N - K*N*torch.log(sigma_n2) + logdet_gamma_tot + 2*K*logdet_fdt_m1_R
        sigma_n=torch.sqrt(sigma_n2).item()
        
    return val, [κ,c,scaleAdv,s,sigma_n]


# %%


def eval_lk_cond_bis(param,z0,z_cond,R,Cmh,Ch,B,
                 lanczos_steps=50, num_samples=30,seed=42):

    # ## Covariance parameters
    if len(param) == 5:
        # κ,c,scaleAdv,s,sigma_n = param
        κ,c,scaleAdv,s,sigma_n = param
        estim_sigma_n = True
    else:
        κ,c,scaleAdv,s = param
        sigma_n=1.0
        estim_sigma_n = False
    
    δt=0.25
    
    ## Noise coloring
    fdt_m1_norm = build_fdt_m1((1.0/s**2)*R,1.0)*(1/tau_calc(1.0,1.0))
    tau=tau_calc(s,1.0)
    fdt_m1=(s**2/sigma_n)*fdt_m1_norm

    # fdt_m1 = (1.0/sigma_n)*build_fdt_m1(R,s)*(1/tau_calc(s,1.0))
    # fdtR_m1_op = SparseLinearOperator(fdt_m1)
    # logdet_fdt_m1_R = fdtR_m1_op.logdet(lanczos_steps, num_samples,seed)
    fdtR_m1_norm_op = SparseLinearOperator(fdt_m1_norm)
    logdet_fdt_m1_R_norm = fdtR_m1_norm_op.logdet(lanczos_steps, num_samples,seed)
    N=fdt_m1.shape[0]
    logdet_fdt_m1_R = logdet_fdt_m1_R_norm + N*np.log(s**2/sigma_n)

    ## Creation of gamma with scaleAdv
    Gamma_list = build_list_gamma(R,B,Cmh,scaleAdv,κ,δt/c,δt/c)
    K=len(Gamma_list)
    
    ## Create the vector of linearOperatos of Gamma^TGamma and compute its logdet in parallel
    logdet_gammat_gamma=[]
    for i in range(len(Gamma_list)):
        gammat_gamma_i = torch.sparse.mm((Gamma_list[i]).transpose(0, 1), (Gamma_list[i]))
        gammat_gamma_op_i = SparseLinearOperator(gammat_gamma_i)
        logdet_gammat_gamma.append(gammat_gamma_op_i.logdet(lanczos_steps, num_samples,seed))
    logdet_gamma_tot = sum(logdet_gammat_gamma)
    
    
    ## Create L, DZ and DX
    L = build_Lop_all(*Gamma_list)
    DX = build_D1op(fdt_m1,K-1)
    DCh = build_D1op(Ch,K-1)

    ## Compute quadratic form as norm^2 of Q^(1/2)z
    z_torch  = torch.tensor(z_cond,dtype=torch.float64)
    x_1 = DCh._matmul(z_torch)
    z_torch_0  = torch.tensor(z0,dtype=torch.float64)
    x_10 = DCh._matmul(z_torch_0)
    x_2 = L._matmul(x_1)-x_10
    quad = torch.norm(DX._matmul(x_2),p=2).pow(2)
    
    # print(logdet_fdt_m1_R_norm, N*np.log(fact),quad,2*K*logdet_fdt_m1_R, K*N*torch.log(quad/(K*N)))
    # Profile likelihood for sigma_n
    if estim_sigma_n:
        val= -quad + logdet_gamma_tot + 2*K*logdet_fdt_m1_R
    else:
        N=Ch.shape[0]
        sigma_n2 = quad/(K*N)
        val= -K*N - K*N*torch.log(sigma_n2) + logdet_gamma_tot + 2*K*logdet_fdt_m1_R
        sigma_n=torch.sqrt(sigma_n2).item()
        
    return val, [κ,c,scaleAdv,s,sigma_n]


# %%
