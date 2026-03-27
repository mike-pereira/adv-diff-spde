
#%%

from sksparse.cholmod import cholesky

import torch
import numpy as np
import scipy.sparse as sp
from sksparse.cholmod import cholesky

import torch
import numpy as np
import scipy.sparse as sp
from functools import partial

from util import *
from solvers import *

from concurrent.futures import ThreadPoolExecutor

lo.settings.max_cg_iterations(10000)


#%%

def block_tridiag(Diag_blocks, Up_blocks=None, Low_blocks=None):
    K = len(Diag_blocks)
    N = Diag_blocks[0].shape[0]
    
    # build block grid
    blocks = [[None]*K for _ in range(K)]

    for i in range(K):
        blocks[i][i] = Diag_blocks[i]
        if i > 0 and (Low_blocks is not None):
            blocks[i][i-1] = Low_blocks[i-1]
        if i < K-1 and (Up_blocks is not None):
            blocks[i][i+1] = Up_blocks[i]


    M = sp.block_array(blocks, format="csc")

    return M



#%%

## Build precision matrices

def build_Q_from_mat(Cd,gamma_list,Qinit,Qnoise):
    N=Cd.shape[0]
    K=len(gamma_list)
    I_n=sp.eye(N)
    D_sqrtC=block_tridiag([Cd]*(K+1))
    L_Gamma=block_tridiag([I_n]+gamma_list,None,[-I_n]*K)
    D_init_noise=block_tridiag([Qinit]+[Qnoise]*K)
    return D_sqrtC @ (L_Gamma.T) @ D_init_noise @ L_Gamma @ D_sqrtC

def build_Qhalf_from_mat(Cd,gamma_list,Qinit_half,Qnoise_half):
    N=Cd.shape[0]
    K=len(gamma_list)
    I_n=sp.eye(N)
    D_sqrtC=block_tridiag([Cd]*(K+1))
    L_Gamma=block_tridiag([I_n]+gamma_list,None,[-I_n]*K)
    D_init_noise=block_tridiag([Qinit_half]+[Qnoise_half]*K)
    return D_sqrtC @ (L_Gamma.T) @ D_init_noise 


def build_Q_from_param(κ,c,scaleAdv,s,sigma_n,extra1,Cd,R,B_list,δt=0.25,
                       half=False):
    
    N=Cd.shape[0]
    K=len(B_list)
    
    lbd=δt/c
    
    poly = κ**2 * sp.eye(N) + R
    gamma_list = []
    term = sp.eye(N) + extra1 * lbd * (poly + scaleAdv * B_list[0] )
    gamma_list.append(term)
    for i in range(1,len(B_list)):
        # Ensure poly is sparse and exponentiate correctly
        term = sp.eye(N) + lbd * (poly + scaleAdv *  B_list[i] )
        gamma_list.append(term)
    if half:
        f_noise_m1=(1/sigma_n)*build_fdt_m1(R,1.0,s,scipy=True)
        f_init_m1=(1/((extra1**0.5)*sigma_n))*build_fdt_m1(R,1.0,s,scipy=True)
        f_init_m1 = (gamma_list[0].T) @ f_init_m1
        return sp.csc_matrix(build_Qhalf_from_mat(Cd,gamma_list,f_init_m1,f_noise_m1))
    else:
        f_noise_m2=(1/sigma_n**2)*build_fdt_m2(R,s,scipy=True)
        f_init_m2=(1/(extra1*sigma_n**2))*build_fdt_m2(R,s,scipy=True)
        f_init_m2 = (gamma_list[0].T) @ f_init_m2 @ gamma_list[0]
        return sp.csc_matrix(build_Q_from_mat(Cd,gamma_list,f_init_m2,f_noise_m2))

# %%


class build_Qop(lo.LinearOperator):
    def __init__(self,
                 Cd: torch.Tensor,
                 Qinit: torch.Tensor,
                 Qnoise: torch.Tensor,
                 K,
                 *Gamma_list: torch.Tensor):
        
        self.K = K
        self.Kb=self.K+1
        self.Gamma_list = list(Gamma_list)
        self.Gamma_list=[self.Gamma_list[0]]*self.K
        self.L_Gamma=build_Lop(*self.Gamma_list)
        self.D_Ch = build_D1op(Cd,self.K)
        self.Qinit=Qinit
        self.Qnoise=Qnoise
        self.D_op = build_D2op(self.Qinit,self.Qnoise,self.K)
        self.n = Cd.shape[0]
        self.max_workers=5
        super().__init__(self.D_Ch.rest,self.Qinit,self.Qnoise,self.K,*Gamma_list)
    
    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure x is 2D: (n*K, batch_size)
        if x.dim() == 1:
            x = x.unsqueeze(1)  # shape: (n*K, 1)

        out = self.D_Ch.matmul(x)
        out = self.L_Gamma.matmul(out)
        out = self.D_op.matmul(out)
        out = self.L_Gamma.matmul_tranpose(out)
        out = self.D_Ch.matmul(out)
        
        return  out
    
    def _size(self):
        return (self.n*self.Kb,self.n*self.Kb)

    def _transpose_nonbatch(self):
        return self.__class__(self.D_Ch.rest, self.D_op.first,self.D_op.rest,*self.Gamma_list)

    def log_det_gamma(self,i,lanczos_steps=25, num_samples=10,seed=None):
        assert i < self.K
        gammat_gamma_i = torch.sparse.mm((self.Gamma_list[i]).transpose(0, 1), (self.Gamma_list[i]))
        gammat_gamma_op_i = SparseLinearOperator(gammat_gamma_i)
        return gammat_gamma_op_i.logdet(lanczos_steps, num_samples,seed)

    def logdet(self, lanczos_steps=25, num_samples=10,seed=None):
        #return logdet_lanczos(self, lanczos_steps, num_samples)
        logdet_gammat_gamma=np.array([0])
        logdet_gammat_gamma = self.log_det_gamma(0,lanczos_steps,num_samples,seed)
        logdet_gamma_tot = logdet_gammat_gamma * self.K
        logdet_Qinit = SparseLinearOperator(self.Qinit).logdet(lanczos_steps, num_samples,seed)
        logdet_Qnoise = SparseLinearOperator(self.Qnoise).logdet(lanczos_steps, num_samples,seed)
        return logdet_gamma_tot + self.K*logdet_Qnoise+logdet_Qinit


## Use solve to simulate
class build_Qhalfop(lo.LinearOperator):
    def __init__(self,
                 Chalf: torch.Tensor,
                 Qhalfinit: torch.Tensor,
                 Qhalfnoise: torch.Tensor,
                 K,
                 *Gamma_list: torch.Tensor):
        
        self.K = K
        self.Kb=self.K+1
        self.Gamma_list = list(Gamma_list)
        self.Gamma_list=[self.Gamma_list[0]]*self.K
        self.L_Gamma=build_Lop(*self.Gamma_list)
        self.D_Ch = build_D1op(Chalf,self.K)
        self.Cmh=torch.sparse_coo_tensor(Chalf.coalesce().indices(),Chalf.coalesce().values(),Chalf.shape)
        self.D_Cmh = build_D1op(self.Cmh,self.K)
        self.D_op = build_D2op(Qhalfinit,Qhalfnoise,self.K)
        self.n = Chalf.shape[0]
        super().__init__(self.D_Ch.rest, self.D_op.first,self.D_op.rest,*self.Gamma_list)
    
    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure x is 2D: (n*K, batch_size)
        if x.dim() == 1:
            x = x.unsqueeze(1)  # shape: (n*K, 1)
        out = self.D_Ch.matmul(x)
        out = self.L_Gamma.matmul(out)
        out = self.D_op.matmul(out)
        return  out
    
    def _solve(self, rhs: torch.Tensor, preconditioner=None):
        out = rhs.clone()
        out = self.D_op.solve(out)
        out= self.L_Gamma._solve(out)
        out=self.D_Cmh.matmul(out)
        return out
    
    def _size(self):
        return (self.n*self.Kb,self.n*self.Kb)


class build_Qsimop(lo.LinearOperator):
    def __init__(self,
                 Chalf: torch.Tensor,
                 Qinit: torch.Tensor,
                 Qnoise: torch.Tensor,
                 K,
                 *Gamma_list: torch.Tensor):
        
        self.K =K
        self.Kb=self.K+1
        self.Gamma_list = list(Gamma_list)
        self.Gamma_list=[self.Gamma_list[0]]*self.K
        self.L_Gamma=build_Lop(*self.Gamma_list)
        self.D_Ch = build_D1op(Chalf,self.K)
        self.Cmh=torch.sparse_coo_tensor(Chalf.coalesce().indices(),1/Chalf.coalesce().values(),Chalf.shape)
        self.D_Cmh = build_D1op(self.Cmh,self.K)
        self.Qinit_mat, self.Qinit_chol = prepare_precond_solve(Qinit,True)
        self.Qnoise_mat, self.Qnoise_chol = prepare_precond_solve(Qnoise,True)
        self.n = Chalf.shape[0]
        super().__init__(self.D_Ch.rest, Qinit,Qnoise,K,*self.Gamma_list)
    

    
    def apply_chol(self,Q_chol,rhs0: torch.Tensor):
        rhs = rhs0.detach().cpu().numpy()
        y = Q_chol.apply_P(rhs)
        y =Q_chol.L().T @ (y)
        y=((np.sqrt(Q_chol.D())).reshape(y.shape))*y
        res=torch.from_numpy(y).to(device=rhs0.device, dtype=rhs0.dtype)
        return res.reshape(rhs0.shape)
    
    def apply_inv_chol(self,Q_chol,rhs0: torch.Tensor):
        rhs = rhs0.detach().cpu().numpy()
        # y=Q_chol.solve_DLt(rhs)
        # y = Q_chol.apply_Pt(y)
        Dmh=(1.0 / np.sqrt(Q_chol.D())).reshape(rhs.shape)
        y=Q_chol.apply_Pt(Q_chol.solve_Lt( Dmh * rhs))
        return torch.from_numpy(y).to(device=rhs0.device, dtype=rhs0.dtype)
    
    
    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure x is 2D: (n*K, batch_size)
        if x.dim() == 1:
            x = x.unsqueeze(1)  # shape: (n*K, 1)
        out = self.D_Ch.matmul(x)
        out = self.L_Gamma.matmul(out)
        x = out.clone().view(self.K+1, self.n, -1)
        out = [self.apply_chol(self.Qinit_chol,x[0])]
        for i in range(self.K):
            out.append(self.apply_chol(self.Qnoise_chol,x[i+1]))
        out = torch.cat(tuple(out), dim=0)        
        return  out
    
    def sim(self, rhs: torch.Tensor, preconditioner=None):
        x = rhs.clone().view(self.K+1, self.n, -1)
        out = [self.apply_inv_chol(self.Qinit_chol,x[0])]
        for i in range(self.K):
            out.append(self.apply_inv_chol(self.Qnoise_chol,x[i+1]))
        out = torch.cat(tuple(out), dim=0)
        out= self.L_Gamma._solve(out)
        out=self.D_Cmh.matmul(out)
        return out
    
    def _size(self):
        return (self.n*self.Kb,self.n*self.Kb)



#%%


def prepare_precond_solve(torch_mat,useCholesky):
    if useCholesky:
        torch_mat_export=torch_sparse_to_csr(torch_mat)
        return  torch_mat_export, cholesky(torch_mat_export)
    else:
        return torch_mat, SparseLinearOperator(torch_mat)
    

class build_QpAAT(lo.LinearOperator):
    def __init__(self,
                 A: torch.Tensor,
                 AAT: torch.Tensor,
                 taum2,
                 Cd: torch.Tensor,
                 Qinit: torch.Tensor,
                 Qnoise: torch.Tensor,
                 K,
                 *Gamma_list: torch.Tensor,
                 ):
        
        
        self.useCholesky=True
        self.Q = build_Qop(Cd,Qinit,Qnoise,K,*Gamma_list)
        self.K= torch.as_tensor(K, dtype=int) 
        self.Kb = self.K +1
        self.n = Cd.shape[0]
        self.taum2=torch.as_tensor(taum2, dtype=Cd.dtype)
        self.D_AAT = build_D1op(AAT,self.K,1.0,1.0)
        self.iteration = 0 
        self.D_A = build_D1op(A,self.K,1.0,1.0)
        
        ## First diagonal block of Q + AA^T
        self.Qbeg_mat, self.Qbeg_chol = prepare_precond_solve(Cd @ (Qinit + Qnoise) @ Cd + taum2 * AAT,self.useCholesky)
        
        ## Middle diagonal blocks of Q + AA^T
        self.Qmid_mat, self.Qmid_chol = prepare_precond_solve(Cd @ ((self.Q.Gamma_list[0]).T @ Qnoise @ (self.Q.Gamma_list[0])+ Qnoise) @ Cd + taum2 * AAT,self.useCholesky)

        ## Last diagonal block of Q + AA^T 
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
        for i in range(1, Kb-1):
            x[i*N:(i+1)*N] = (self.Qmid_chol).solve_A(rhs[i*N:(i+1)*N])
            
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
        for i in range(1, Kb-1):
            # On soustrait la contribution du bloc précédent (L)
            target = rhs[i*N:(i+1)*N] - (self.Moff).T @ x[(i-1)*N:i*N]
            x[i*N:(i+1)*N] = (self.Qmid_chol).solve_A(target)
            
        # Dernier bloc (K-1)
        target_end = rhs[-N:] - (self.Moff).T @ x[-2*N:-N]
        x[-N:] = (self.Qend_chol).solve_A(target_end)
        
        # --- 2. Central Step (Multiplication par D) ---
        # Indispensable pour la symétrie du préconditionneur dans le CG
        x[:N] = self.Qbeg_mat @ x[:N]
        for i in range(1, Kb-1):
            x[i*N:(i+1)*N] = (self.Qmid_mat) @ x[i*N:(i+1)*N]
        x[-N:] = self.Qend_mat @ x[-N:]
        
        # --- 3. Backward Sweep (Résolution de (D + U)y = x) ---
        # Dernier bloc (K-1)
        y[-N:] = self.Qend_chol.solve_A(x[-N:])
        
        # Blocs intermédiaires (de K-2 à 1)
        # range(K-2, 0, -1) va de K-2 à 1 inclus
        for i in range(Kb-2, 0, -1):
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
    
    
# %%
