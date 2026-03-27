#%%

import torch
import numpy as np




def apply_inv_chol(Q_chol,rhs0: torch.Tensor):
    rhs = rhs0.detach().cpu().numpy()
    Dmh=(1.0 / np.sqrt(Q_chol.D())).reshape(rhs.shape)
    y=Q_chol.apply_Pt(Q_chol.solve_Lt( Dmh * rhs))
    return torch.from_numpy(y).to(device=rhs0.device, dtype=rhs0.dtype)

def apply_inv(Q_chol,rhs0: torch.Tensor):
    rhs = rhs0.detach().cpu().numpy()
    y=Q_chol.solve_A(rhs)
    return torch.from_numpy(y).to(device=rhs0.device, dtype=rhs0.dtype)


def solve_gamma(lu_Gamma,rhs0):
    y = lu_Gamma.solve(rhs0.cpu().numpy())
    return torch.from_numpy(y).to(device=rhs0.device, dtype=rhs0.dtype)


def sim_func(Cmh_sparse,Qinit_chol,Qnoise_chol,lbd,lu_gamma_list):
    Kp=len(lu_gamma_list)
    N=Cmh_sparse.shape[0]
    xx = torch.randn((Kp+1,N),dtype=torch.float64)
    xx[0]= apply_inv_chol(Qinit_chol,xx[0])
    for i in range(Kp):
        w=np.sqrt(lbd)* apply_inv_chol(Qnoise_chol,xx[i+1])
        xx[i+1] = solve_gamma(lu_gamma_list[i],xx[i]+w)
    zz=(Cmh_sparse @ xx.T).T
    return zz.flatten()


def sim_func_diff(Cmh_sparse,Qinit_chol,Qnoise_chol,lbd,lu_gamma,Kp):
    N=Cmh_sparse.shape[0]
    xx = torch.randn((Kp+1,N),dtype=torch.float64)
    xx[0]= apply_inv_chol(Qinit_chol,xx[0])
    for i in range(Kp):
        w=np.sqrt(lbd)* apply_inv_chol(Qnoise_chol,xx[i+1])
        xx[i+1] = solve_gamma(lu_gamma,xx[i]+w)
    zz=(Cmh_sparse @ xx.T).T
    return zz.flatten()


def sim_func_cond(z0,Ch_sparse,Cmh_sparse,Qnoise_half_chol,lbd,lu_gamma_list):
    Kp=len(lu_gamma_list)
    N=Cmh_sparse.shape[0]
    xx = torch.randn((Kp+1,N),dtype=torch.float64)
    xx[0]= Ch_sparse @ torch.tensor(z0,dtype=torch.float64)
    for i in range(Kp):
        w=np.sqrt(lbd)* apply_inv(Qnoise_half_chol,xx[i+1])
        xx[i+1]=w
        xx[i+1] = solve_gamma(lu_gamma_list[i],xx[i]+w)
    zz=(Cmh_sparse @ xx.T).T
    return zz.flatten()
# %%
