
#%%

from sksparse.cholmod import cholesky,analyze

import torch
import numpy as np


from util import *
from solvers import *
from prec_bis import *


#%%


class build_Qkrig(lo.LinearOperator):
    def __init__(self,
                 A: torch.Tensor,
                 AAT: torch.Tensor,
                 taum2,
                 Cd: torch.Tensor,
                 Qinit: torch.Tensor,
                 Qnoise: torch.Tensor,
                 K,
                 *Gamma_list: torch.Tensor,
                 Kdat=None
                 ):
        
        
        self.useCholesky=True
        self.Q = build_Qop(Cd,Qinit,Qnoise,K,*Gamma_list)
        self.K= torch.as_tensor(K, dtype=int) 
        self.Kb = self.K +1
        self.n = Cd.shape[0]
        self.taum2=torch.as_tensor(taum2, dtype=Cd.dtype)
        self.iteration = 0 
        if Kdat is None:
            self.Kdat=self.K-1 ## Index of the last Gamma
        else:
            self.Kdat=Kdat ## Index of the last Gamma between observed time steps
        self.useKdat = True if self.Kdat < self.K -1 else False
        
        self.D_AAT = build_R1op_bis(AAT,self.Kb,self.Kdat+2)
        self.D_A = build_R1op(A,self.Kb,self.Kdat+2)
        
        ## First diagonal block of Q + AA^T
        self.Qbeg_mat, self.Qbeg_chol = prepare_precond_solve(Cd @ (Qinit + Qnoise) @ Cd + taum2 * AAT,self.useCholesky)
        
        ## Middle diagonal blocks of Q + AA^T
        self.Qmid_mat, self.Qmid_chol = prepare_precond_solve(Cd @ ((self.Q.Gamma_list[0]).T @ Qnoise @ (self.Q.Gamma_list[0])+ Qnoise) @ Cd + taum2 * AAT,self.useCholesky)

        ## Middle diagonal blocks of Q + AA^T
        self.Qmid_mat_nodat, self.Qmid_chol_nodat = prepare_precond_solve(Cd @ ((self.Q.Gamma_list[0]).T @ Qnoise @ (self.Q.Gamma_list[0])+ Qnoise) @ Cd,self.useCholesky)
        
        ## Last diagonal block of Q + AA^T 
        if self.Kdat < self.K -1:
            self.Qend_mat, self.Qend_chol = prepare_precond_solve(Cd @ ((self.Q.Gamma_list[-1]).T @ Qnoise @ (self.Q.Gamma_list[-1])) @ Cd,self.useCholesky)
        else:
            self.Qend_mat, self.Qend_chol = prepare_precond_solve(Cd @ ((self.Q.Gamma_list[-1]).T @ Qnoise @ (self.Q.Gamma_list[-1])) @ Cd+ taum2 * AAT,self.useCholesky)
        
        
        ## Off diagonal block of Qs + AA^T
        if self.useCholesky:
            self.Moff=(-torch_sparse_to_csr(Cd @ (Qnoise @ (self.Q.Gamma_list[0])) @ Cd))
        else:
            self.Moff=( -(Cd @ (Qnoise @ (self.Q.Gamma_list[0])) @ Cd))
        
        super().__init__(self.D_AAT.rest,self.taum2,self.Q.D_Ch.rest, self.Q.D_op.first,self.Q.D_op.rest,self.K,*self.Q.Gamma_list)
    
    
    
    def matmul_Q(self, x: torch.Tensor) -> torch.Tensor:
        return  self.Q._matmul(x)
    
    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure x is 2D: (n*K, 1) or (n*K, batch_size)
        self.iteration += 1
        
        #print(f"[CG matmul] Iteration {self.iteration}")
        
        if x.dim() == 1:
            x = x.unsqueeze(1)  # (n*K, 1)

        # matmul_Q must support 2D input
        out1 = self.matmul_Q(x)  # shape: (n*K, 1) or (n*K, batch_size)
        out2 = self.taum2 * self.D_AAT.matmul(x)

        out = out1 + out2
        return  out
    
    def _size(self):
        return (self.n*self.Kb,self.n*self.Kb)

    def _transpose_nonbatch(self):
        return self.__class__(self.Q.D_Ch.rest, self.Q.D_op.first,self.Q.D_op.rest,*self.Q.Gamma_list,self.D_AAT.rest,self.taum2)
    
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
        
        # --- 1. Forward Sweep (Résolution de (D + L)x = rhs) ---
        # Premier bloc (0)
        x[:N] = self.Qbeg_chol.solve_A(rhs[:N])
        
        # Blocs intermédiaires (de 1 à Kb-2)
        # range(1, Kb-1) va de 1 à Kb-2 inclus
        for i in range(1, self.Kdat+1):
            x[i*N:(i+1)*N] = (self.Qmid_chol).solve_A(rhs[i*N:(i+1)*N])
        for i in range(self.Kdat+1, self.K):
            x[i*N:(i+1)*N] = (self.Qmid_chol_nodat).solve_A(rhs[i*N:(i+1)*N])
            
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
        
        # --- 1. Forward Sweep (Résolution de (D + L)x = rhs) ---
        # Premier bloc (0)
        x[:N] = self.Qbeg_chol.solve_A(rhs[:N])
        
        # Blocs intermédiaires (de 1 à K-2)
        # range(1, K-1) va de 1 à K-2 inclus
        for i in range(1, self.Kdat+1):
            # On soustrait la contribution du bloc précédent (L)
            target = rhs[i*N:(i+1)*N] - (self.Moff).T @ x[(i-1)*N:i*N]
            x[i*N:(i+1)*N] = (self.Qmid_chol).solve_A(target)
        for i in range(self.Kdat+1, self.K):
            # On soustrait la contribution du bloc précédent (L)
            target = rhs[i*N:(i+1)*N] - (self.Moff).T @ x[(i-1)*N:i*N]
            x[i*N:(i+1)*N] = (self.Qmid_chol_nodat).solve_A(target)
            
        # Dernier bloc (K-1)
        target_end = rhs[-N:] - (self.Moff).T @ x[-2*N:-N]
        x[-N:] = (self.Qend_chol).solve_A(target_end)
        
        # --- 2. Central Step (Multiplication par D) ---
        # Indispensable pour la symétrie du préconditionneur dans le CG
        x[:N] = self.Qbeg_mat @ x[:N]
        for i in range(1, self.Kdat+1):
            x[i*N:(i+1)*N] = (self.Qmid_mat) @ x[i*N:(i+1)*N]
        for i in range(self.Kdat+1, self.K):
            x[i*N:(i+1)*N] = (self.Qmid_mat_nodat) @ x[i*N:(i+1)*N]
        x[-N:] = self.Qend_mat @ x[-N:]
        
        # --- 3. Backward Sweep (Résolution de (D + U)y = x) ---
        # Dernier bloc (K-1)
        y[-N:] = self.Qend_chol.solve_A(x[-N:])
        
        # Blocs intermédiaires (de K-2 à 1)
        # range(K-2, 0, -1) va de K-2 à 1 inclus
        for i in range(self.K-1, self.Kdat, -1):
            # On soustrait la contribution du bloc suivant (U)
            target_back = x[i*N:(i+1)*N] - (self.Moff) @ y[(i+1)*N:(i+2)*N]
            y[i*N:(i+1)*N] = (self.Qmid_chol_nodat).solve_A(target_back)
        for i in range(self.Kdat, 0, -1):
            # On soustrait la contribution du bloc suivant (U)
            target_back = x[i*N:(i+1)*N] - (self.Moff) @ y[(i+1)*N:(i+2)*N]
            y[i*N:(i+1)*N] = (self.Qmid_chol).solve_A(target_back)
        
        # Premier bloc (0)
        target_start = x[:N] - (self.Moff) @ y[N:2*N]
        y[:N] = self.Qbeg_chol.solve_A(target_start)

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
 
    def kriging(self, dat,
                    alg="GMRES",
                    nbiter_max=50,
                    tol=1e-4,initJacobi=True,
                    true_res_freq=1,
                    verbose=True):
        rhs = self.D_A.matmul(dat)
        return self.taum2 * self.solve(rhs,
                                        alg=alg,
                                        nbiter_max=nbiter_max,
                                        tol=tol,initJacobi=initJacobi,
                                        true_res_freq=true_res_freq,
                                        verbose=verbose)
          
    def logdet(self, lanczos_steps=25, num_samples=10,seed=None):
        return logdet_lanczos(self, lanczos_steps, num_samples,seed)
    

