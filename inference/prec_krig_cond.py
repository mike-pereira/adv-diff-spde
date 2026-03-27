
#%%

from sksparse.cholmod import cholesky,analyze

import torch
import numpy as np


from util import *
from solvers import *
from prec_chol import *


#%%

class build_Qkrig(lo.LinearOperator):
    def __init__(self,
                 A: torch.Tensor,
                 AAT: torch.Tensor,
                 taum2,
                 Ch: torch.Tensor,
                 Qnoise: torch.Tensor,
                 *Gamma_list: torch.Tensor,
                 Kdat=None
                 ):
        
        
        self.useCholesky=True
        self.K= torch.as_tensor(len(Gamma_list), dtype=int) 
        self.Kb = self.K
        self.n = Ch.shape[0]
        
        self.tdtype = Ch.dtype
        
        self.D_Ch = build_D1op(Ch,self.K-1)
        Cmh=torch.sparse_coo_tensor(Ch.coalesce().indices(),1/Ch.coalesce().values(),Ch.shape)
        self.D_Cmh = build_D1op(Cmh,self.K-1)
        self.D_Qnoise = build_D1op(Qnoise,self.K-1)
        self.L_Gamma = build_Lop_all(*Gamma_list)
        self.Gamma_list = list(Gamma_list)


        self.taum2=torch.as_tensor(taum2, dtype=Ch.dtype)
        self.iteration=0
        if Kdat is None:
            self.Kdat=self.K-1 ## Index of the last Gamma
        else:
            self.Kdat=Kdat ## Index of the last Gamma between observed time steps
        self.useKdat = True if self.Kdat < self.K -1 else False
        
        self.D_AAT = build_R1op_bis(AAT,self.Kb,self.Kdat+1)
        self.D_A = build_R1op(A,self.Kb,self.Kdat+1)
        
        ## First diagonal block of Q + AA^T
        # self.Qbeg_mat, self.Qbeg_chol = prepare_precond_solve(Ch @ (Qinit + Qnoise) @ Ch + taum2 * AAT,self.useCholesky)
        
        ## Middle diagonal blocks of Q + AA^T
        self.Qmid_mat_list=[]
        self.Qmid_chol_list=[]
        self.chol_pattern = analyze(torch_sparse_to_csr(Ch @ ((self.Gamma_list[0]).T @ Qnoise @ (self.Gamma_list[0])+ Qnoise) @ Ch + taum2 * AAT))
        for k in range(0,self.Kdat):
            Qmid_mat, Qmid_chol = prepare_precond_solve(Ch @ ((self.Gamma_list[k]).T @ Qnoise @ (self.Gamma_list[k])+ Qnoise) @ Ch + taum2 * AAT,self.useCholesky)
            self.Qmid_mat_list.append(Qmid_mat)
            self.Qmid_chol_list.append(Qmid_chol)
        for k in range (self.Kdat,self.K-1):
            Qmid_mat, Qmid_chol = prepare_precond_solve(Ch @ ((self.Gamma_list[k]).T @ Qnoise @ (self.Gamma_list[k])+ Qnoise) @ Ch,self.useCholesky)
            self.Qmid_mat_list.append(Qmid_mat)
            self.Qmid_chol_list.append(Qmid_chol)
        
        ## Last diagonal block of Q + AA^T 
        if self.Kdat < self.K -1:
            self.Qend_mat, self.Qend_chol = prepare_precond_solve(Ch @ ((self.Gamma_list[-1]).T @ Qnoise @ (self.Gamma_list[-1])) @ Ch,self.useCholesky)
        else:
            self.Qend_mat, self.Qend_chol = prepare_precond_solve(Ch @ ((self.Gamma_list[-1]).T @ Qnoise @ (self.Gamma_list[-1])) @ Ch+ taum2 * AAT,self.useCholesky)
        
        ## Off diagonal block of Qs + AA^T
        self.Moff_list=[]
        for k in range(0,self.K):
            if self.useCholesky:
                self.Moff_list.append(-torch_sparse_to_csr(Ch @ (Qnoise @ (self.Gamma_list[k])) @ Ch))
            else:
                self.Moff_list.append( -(Ch @ (Qnoise @ (self.Gamma_list[k])) @ Ch))
        
        super().__init__()
    
    
    def matmul_Q_cond(self, x: torch.Tensor) -> torch.Tensor:
         # Ensure x is 2D: (n*K, batch_size)
        if x.dim() == 1:
            x = x.unsqueeze(1)  # shape: (n*K, 1)

        out = self.D_Ch._matmul(x)
        out = self.L_Gamma._matmul(out)
        out = self.D_Qnoise._matmul(out)
        out = self.L_Gamma._matmul_tranpose(out)
        out = self.D_Ch._matmul(out)
        
        return  out
    
    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure x is 2D: (n*K, 1) or (n*K, batch_size)
        self.iteration += 1
        
        #print(f"[CG matmul] Iteration {self.iteration}")
        
        if x.dim() == 1:
            x = x.unsqueeze(1)  # (n*K, 1)

        # matmul_Q must support 2D input
        out1 = self.matmul_Q_cond(x)  # shape: (n*K, 1) or (n*K, batch_size)
        out2 = self.taum2 * self.D_AAT.matmul(x)

        out = out1 + out2
        return  out
    
    def _size(self):
        return (self.n*self.Kb,self.n*(self.Kdat+1))

    # def _transpose_nonbatch(self):
    #     return self.__class__(self.Q.D_Ch.rest, self.Q.D_op.first,self.Q.D_op.rest,*self.Q.Gamma_list,self.D_AAT.rest,self.taum2)
    
    def diag_solve(self, rhs0):
        N = self.n
        Kb = self.Kb
        if rhs0.dim() == 1:
            rhs0 = rhs0.unsqueeze(1)
            
        if self.useCholesky: 
            rhs = rhs0.detach().cpu().numpy()
            x = np.zeros_like(rhs)
        else:
            rhs=rhs0.clone()
            x = torch.zeros_like(rhs,dtype=rhs0.dtype)
        
  
        for i in range(0, self.Kb-1):
            x[i*N:(i+1)*N] = (self.Qmid_chol_list[i]).solve_A(rhs[i*N:(i+1)*N])
        # Dernier bloc (Kb-1)
        x[-N:] = self.Qend_chol.solve_A(rhs[-N:])
        
        if self.useCholesky:
            return torch.from_numpy(x).to(device=rhs0.device, dtype=rhs0.dtype)
        else:
            return x
    
    def precond(self, rhs0):
        N = self.n
        Kb = self.Kb
        if rhs0.dim() == 1:
            rhs0 = rhs0.unsqueeze(1)
        
        if self.useCholesky: 
            rhs = rhs0.detach().cpu().numpy()
            x = np.zeros_like(rhs)
            y = np.zeros_like(rhs)
        else:
            rhs=rhs0.clone()
            x = torch.zeros_like(rhs,dtype=rhs0.dtype)
            y = torch.zeros_like(rhs,dtype=rhs0.dtype)
        
  
        for i in range(0, Kb-1):
            # On soustrait la contribution du bloc précédent (L)
            if i==0:
                target = rhs[i*N:(i+1)*N]
            else:
                target = rhs[i*N:(i+1)*N] - (self.Moff_list[i]).T @ x[(i-1)*N:i*N]
            x[i*N:(i+1)*N] = (self.Qmid_chol_list[i]).solve_A(target)
        target_end = rhs[-N:] - (self.Moff_list[-1]).T @ x[-2*N:-N]
        x[-N:] = (self.Qend_chol).solve_A(target_end)
        
        # --- 2. Central Step (Multiplication par D) ---
        # Indispensable pour la symétrie du préconditionneur dans le CG
        for i in range(0, Kb-1):
            x[i*N:(i+1)*N] = (self.Qmid_mat_list[i]) @ x[i*N:(i+1)*N]
        x[-N:] = self.Qend_mat @ x[-N:]
        
        # --- 3. Backward Sweep (Résolution de (D + U)y = x) ---
        # Dernier bloc (K-1)
        y[-N:] = self.Qend_chol.solve_A(x[-N:])
        for i in range(Kb-2, -1, -1):
            # On soustrait la contribution du bloc suivant (U)
            target_back = x[i*N:(i+1)*N] - (self.Moff_list[i]) @ y[(i+1)*N:(i+2)*N]
            y[i*N:(i+1)*N] = (self.Qmid_chol_list[i]).solve_A(target_back)

        if self.useCholesky:
            return torch.from_numpy(y).to(device=rhs0.device, dtype=rhs0.dtype)
        else:
            return y

    ## Redefine solve
    def solve(self, rhs,
                    alg="GMRES",
                    nbiter_max=50,
                    tol=1e-4,initJacobi=True,
                    true_res_freq=1,
                    verbose=True):
        if alg == "GMRES":
            x = solve_GMRES(self,rhs,nbiter_max=nbiter_max,tol=tol,
                            initJacobi=initJacobi,true_res_freq=true_res_freq,
                            verbose=verbose)
        elif alg == "PCG":
            x = solve_PCG(self,rhs,nbiter_max=nbiter_max,tol=tol,initJacobi=initJacobi,
                        verbose=verbose)
        else:
            x = solve_GS(self,rhs,nbiter_max=nbiter_max,tol=tol,initJacobi=initJacobi,
                        verbose=verbose)
        return x

    def compute_mean_z_cond(self,z0):
        N = self.n
        Kb = self.Kb
        # N_spat_obs = self.D_A.rest.shape[1]
        mean_z_cond=torch.zeros((N*Kb,1),dtype=self.tdtype)
        mean_z_cond[:N,0]=torch.tensor(z0[:N],dtype=self.tdtype)
        mean_z_cond = self.D_Ch._matmul(mean_z_cond)
        mean_z_cond = self.L_Gamma._solve(mean_z_cond)
        mean_z_cond = self.D_Cmh._matmul(mean_z_cond)
        return mean_z_cond
    
    def compute_res_krig(self,z0,z_cond):
        mean_z_cond = self.compute_mean_z_cond(z0)
        return z_cond - self.D_A._matmul_transpose(mean_z_cond.flatten())

        # return z_cond - self.D_AT._matmul(mean_z_cond)
        
        # z_dat_aft=z_dat[N_spat_obs:]

        
        
        # Lz_dat=QpAAT.D_Ch.matmul(z0_k)
        # Lz_dat=QpAAT.L_Gamma.solve(Lz_dat)
        # D_Cmh=build_D(Cmh_sparse.T,Kb)
        # Lz_dat=D_Cmh.matmul(Lz_dat)
        
        # ## Multiply
        # D_A=build_D(A_sparse,Kb)
        # D_AT=build_D(A_sparse.T,Kb)

        # ATLz_dat=D_AT.matmul(Lz_dat)
        # rhs_krig=D_A.matmul(z_dat_aft-ATLz_dat)
        
        # return rhs_krig
    
    def kriging(self, z0,z_cond,
                    alg="GMRES",
                    nbiter_max=50,
                    tol=1e-4,initJacobi=True,
                    true_res_freq=1,
                    verbose=True):
        
        mean_z_cond = self.compute_mean_z_cond(z0)
        dat_res = z_cond - self.D_A._matmul_transpose(mean_z_cond.flatten())
        rhs = self.D_A.matmul(dat_res)
        krig_res= self.taum2 * self.solve(rhs,
                                        alg=alg,
                                        nbiter_max=nbiter_max,
                                        tol=tol,initJacobi=initJacobi,
                                        true_res_freq=true_res_freq,
                                        verbose=verbose)
        return mean_z_cond.reshape(krig_res.shape) + krig_res
    
    def logdet(self, lanczos_steps=25, num_samples=10,seed=None):
        return logdet_lanczos(self, lanczos_steps, num_samples,seed)
    
    
# %%
