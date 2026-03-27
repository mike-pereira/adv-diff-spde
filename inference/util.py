#%%

import os
gpus = [1]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ','.join(map(str, gpus)))

import torch
import linear_operator as lo
from linear_operator.operators import DiagLinearOperator, LowRankRootLinearOperator
from linear_operator.operators import to_linear_operator
from linear_operator.utils.linear_cg import linear_cg
from linear_operator.utils import sparse as sp_utils   # for batched mat-vec
from typing import Tuple
from scipy.special import gamma as gamma_fun
import numpy as np
from scipy.sparse import eye
import scipy.sparse as sp


from linear_operator.settings import num_trace_samples
num_trace_samples._set_value(10)

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)

import scipy.sparse as sp
from scipy.sparse.linalg import splu


#%%

def torch_sparse_to_scipy(A: torch.Tensor) -> sp.csc_matrix:
    """Convert a PyTorch sparse tensor to SciPy CSC sparse matrix."""
    A = A.coalesce()
    values = A.values().cpu().numpy()
    indices = A.indices().cpu().numpy()
    return sp.csc_matrix(
        (values, (indices[0], indices[1])),
        shape=A.shape
    ).tocsc()



def torch_sparse_to_csr(A: torch.Tensor, dtype=np.float64) -> sp.csc_matrix:
    """
    Convert a PyTorch tensor (dense or sparse) to SciPy CSC.
    Designed specifically for CHOLMOD.
    """

    if not isinstance(A, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor")

    # ---- Dense tensor ----
    if not A.is_sparse:
        return sp.csc_matrix(
            A.detach().cpu().numpy().astype(dtype)
        )

    # ---- Sparse CSR tensor ----
    if getattr(A, "is_sparse_csr", False) or str(A.layout).endswith("sparse_csr"):
        indptr = A.crow_indices().detach().cpu().numpy()
        indices = A.col_indices().detach().cpu().numpy()
        data = A.values().detach().cpu().numpy().astype(dtype)
        shape = tuple(A.size())

        return sp.csr_matrix(
            (data, indices, indptr),
            shape=shape
        ).tocsc()

    # ---- Sparse COO tensor ----
    A = A.coalesce()
    indices = A.indices().detach().cpu().numpy()
    values = A.values().detach().cpu().numpy().astype(dtype)
    shape = tuple(A.shape)

    return sp.coo_matrix(
        (values, (indices[0], indices[1])),
        shape=shape
    ).tocsc()

#%%

def batched_lanczos(matvec, V, m):
    """
    Computes m steps of Lanczos for 's' probe vectors in parallel.
    V: (n, s) probe matrix
    Returns:
        alphas: (m, s) diagonal elements for each probe
        betas: (m-1, s) off-diagonal elements for each probe
    """
    n, s = V.shape
    device = V.device
    dtype = V.dtype

    # 1. Normalize each column (probe) individually
    # Standard SLQ needs normalized vectors to correctly map to Gauss Quadrature
    norms = torch.linalg.norm(V, dim=0, keepdim=True)
    V = V / norms

    alphas = torch.zeros(m, s, device=device, dtype=dtype)
    betas = torch.zeros(m - 1, s, device=device, dtype=dtype)

    V_prev = torch.zeros_like(V)

    for j in range(m):
        W = matvec(V)  # (n, s) -> This is the batched MatVec
        
        if j > 0:
            W = W - betas[j-1, :].unsqueeze(0) * V_prev
        
        # Batch dot product (column-wise)
        alpha = torch.sum(V * W, dim=0) # Result: (s,)
        alphas[j, :] = alpha
        
        W = W - alpha.unsqueeze(0) * V
        
        if j < m - 1:
            beta = torch.linalg.norm(W, dim=0) # Result: (s,)
            # Handle potential breakdown with a small epsilon
            beta_clamped = beta.clamp_min(1e-9)
            betas[j, :] = beta
            V_prev = V
            V = W / beta_clamped
            
    return alphas, betas

def logdet_lanczos(self, lanczos_steps=25, num_samples=10, seed=None,batch_size=10):
    """
    Batched SLQ logdet for the build_QpAAT class.
    """
    n = self.shape[0]
    device = self.device
    dtype = torch.float64
    m = lanczos_steps

    if seed is not None:
        torch.manual_seed(seed)

    total_logdet = 0.0
    processed = 0

    while processed < num_samples:
        curr_s = min(batch_size, num_samples - processed)
        
        # Generate Batch of Rademacher probes (n, curr_s)
        Z = torch.randint(0, 2, (n, curr_s), device=device, dtype=dtype) * 2 - 1
        
        # Run parallel Lanczos
        # self._matmul should ideally handle (n, curr_s) input
        alphas, betas = batched_lanczos(self._matmul, Z, m)
        
        # Compute quadrature for each probe in the batch
        for k in range(curr_s):
            # Reconstruct the tridiagonal matrix T_k for the k-th probe
            Tk = torch.diag(alphas[:, k])
            if m > 1:
                off_diag = torch.diag(betas[:, k], 1) + torch.diag(betas[:, k], -1)
                Tk = Tk + off_diag
            
            # Eigendecomposition of T_k
            eigvals, eigvecs = torch.linalg.eigh(Tk)
            
            # log(A) quadrature: sum( w_i * log(lambda_i) )
            log_eigs = torch.log(eigvals.clamp_min(1e-12))

            weights = eigvecs[0, :] ** 2
            
            # Scale back by ||z||^2 (which is n for Rademacher)
            total_logdet += n * torch.sum(weights * log_eigs)
            
        processed += curr_s
        
    return total_logdet / num_samples

#%% Sparse linear oprators
#---------------------------------------------------

class SparseLinearOperator(lo.LinearOperator):
    r"""
    Wraps a 2-D COO or CSR `torch.sparse_*_tensor` as a LinearOperator.

    *Works on CPU or CUDA.*  Batched right-hand-sides are handled with
    `linear_operator.utils.sparse.bdsmm`, which is the library’s own
    dense-×-sparse kernel.

    Parameters
    ----------
    mat : torch.Tensor with   mat.layout in {torch.sparse_coo, torch.sparse_csr}
        A *square* sparse matrix of shape (N, N).
    """

    def __init__(self, mat: torch.Tensor):
        if mat.dim() != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError("Only square 2-D sparse tensors are supported.")
        if not mat.is_sparse:
            raise TypeError("`mat` must be a sparse COO or CSR tensor.")
        self.mat = mat.coalesce() if mat.layout == torch.sparse_coo else mat
        super().__init__(self.mat)

    # ---------- required primitives ------------------------------------ #
    def _size(self):                          # (<batch>, N, N)
        return torch.Size((*self.mat.shape,))  # no batch dims in this simple impl

    def _transpose_nonbatch(self):
        return self.__class__(self.mat.transpose(0, 1))
    
    ## Compatibility with Cholesky
    def solve_A(self,rhs):
        return self.solve(rhs)

    def _matmul(self, rhs: torch.Tensor):
        """
        rhs: (..., N) or (..., N, C)

        - uses torch.sparse.mm for a single RHS, or bdsmm for batched RHS.
        """
        is_vec = rhs.dim() == 1
        if is_vec:                            # promote to (N, 1)
            rhs = rhs.unsqueeze(-1)

        if rhs.dim() == 2:                    # (N, C)  -- torch kernel is fastest
            out = torch.sparse.mm(self.mat, rhs)        # :contentReference[oaicite:1]{index=1}
        else:                                 # (*, N, C)  use library helper
            out = sp_utils.bdsmm(self.mat, rhs)         # :contentReference[oaicite:2]{index=2}

        return out.squeeze(-1) if is_vec else out

    def logdet(self, lanczos_steps=25, num_samples=10,seed=None):
        return logdet_lanczos(self, lanczos_steps, num_samples,seed)
    # ---------- optional ------------------------------------------------ #
    # Leave _solve undefined -> CG fallback is used (fine for SPD matrices).
    # You could plug in torch.linalg.cg or SciPy if you need a custom solver.



class build_D1op(lo.LinearOperator):
    def __init__(self, repeated_block: torch.Tensor, K: int,l: float=1.0, l1: float=1.0):
        # assert repeated_block.is_sparse
        self.rest = repeated_block
        self.K = torch.as_tensor(K, dtype=int)
        self.n=repeated_block.shape[1]
        self.m=repeated_block.shape[0]
        self.l = torch.as_tensor(l, dtype=float)
        self.l1 = torch.as_tensor(l1, dtype=float)
        super().__init__(self.rest,self.K,self.l,self.l1)

    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        is_vec = x.dim() == 1
        if is_vec:
            x = x.view(self.K+1, self.n, 1)
        else:
            x = x.view(self.K+1, self.n, -1)

        out = [self.l1 * torch.sparse.mm(self.rest, x[0])]
        for i in range(self.K):
            out.append(self.l * torch.sparse.mm(self.rest, x[i+1]))
        out = torch.cat(out, dim=0)
        return out.squeeze(-1) if is_vec else out
    
    def _size(self):
        return (self.m*(self.K+1),self.n*(self.K+1))
    

class build_R1op(lo.LinearOperator):
    def __init__(self, repeated_block: torch.Tensor, Krow: int, Kcol:int):
        # assert repeated_block.is_sparse
        self.rest = repeated_block
        self.Krow = torch.as_tensor(Krow, dtype=int)
        self.Kcol = torch.as_tensor(Kcol, dtype=int)
        self.K = self.Krow-1
        self.Kdat = self.Kcol-2
        self.n=repeated_block.shape[1]
        self.m=repeated_block.shape[0]
        super().__init__(self.rest,self.Krow,self.Kcol)

    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        is_vec = x.dim() == 1
        if is_vec:
            x = x.view(self.Kcol, self.n, 1)
        else:
            x = x.view(self.Kcol, self.n, -1)

        out = [torch.sparse.mm(self.rest, x[0])]
        
        for i in range(1, self.Kdat+1):
            out.append(torch.sparse.mm(self.rest, x[i]))
        for i in range(self.Kdat+1, self.K):
            out.append(torch.zeros(out[0].shape))
        if self.Kdat < self.K-1:
            out.append(torch.zeros(out[0].shape))
        else:
            out.append(torch.sparse.mm(self.rest, x[-1]))
        out = torch.cat(out, dim=0)
        return out.squeeze(-1) if is_vec else out
    
    def _matmul_transpose(self, x: torch.Tensor) -> torch.Tensor:
        is_vec = x.dim() == 1
        if is_vec:
            x = x.view(self.Krow, self.m, 1)
        else:
            x = x.view(self.Krow, self.m, -1)

        out = [torch.sparse.mm(self.rest.T, x[0])]
        for i in range(1, self.Kcol):
            if i < self.Krow:
                out.append(torch.sparse.mm(self.rest.T, x[i]))
            
        out = torch.cat(out, dim=0)
        return out.squeeze(-1) if is_vec else out
    
   

    def _size(self):
        return (self.m*(self.Krow),self.n*(self.Kcol))




class build_R1op_bis(lo.LinearOperator):
    def __init__(self, repeated_block: torch.Tensor, Krow: int, Kcol:int):
        # assert repeated_block.is_sparse
        self.rest = repeated_block
        self.Krow = torch.as_tensor(Krow, dtype=int)
        self.Kcol = torch.as_tensor(Kcol, dtype=int)
        self.K = self.Krow-1
        self.Kdat = self.Kcol-2
        self.n=repeated_block.shape[1]
        self.m=repeated_block.shape[0]
        super().__init__(self.rest,self.Krow,self.Kcol)

    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        is_vec = x.dim() == 1
        if is_vec:
            x = x.view(self.Krow, self.n, 1)
        else:
            x = x.view(self.Krow, self.n, -1)

        out = [torch.sparse.mm(self.rest, x[0])]
        
        for i in range(1, self.Kdat+1):
            out.append(torch.sparse.mm(self.rest, x[i]))
        for i in range(self.Kdat+1, self.K):
            out.append(torch.zeros(out[0].shape))
        if self.Kdat < self.K-1:
            out.append(torch.zeros(out[0].shape))
        else:
            out.append(torch.sparse.mm(self.rest, x[-1]))
        
        # for i in range(1,self.Kcol):
        #     out.append(torch.sparse.mm(self.rest, x[i]))
        # for i in range(self.Kcol, self.Krow):
        #     out.append(torch.zeros(out[0].shape))
            
        out = torch.cat(out, dim=0)
        return out.squeeze(-1) if is_vec else out
    
    def _size(self):
        return (self.m*(self.Krow),self.n*(self.Krow))

class build_D2op(lo.LinearOperator):
    def __init__(self, first_block: torch.Tensor, repeated_block: torch.Tensor, K: int,l: float =1.0, l1: float =1.0):
        # assert repeated_block.is_sparse
        # assert first_block.is_sparse
        self.rest = repeated_block
        self.first = first_block
        self.K = torch.as_tensor(K, dtype=int)
        self.n=repeated_block.shape[1]
        self.l = torch.as_tensor(l, dtype=float)
        self.l1 = torch.as_tensor(l1, dtype=float)
        super().__init__(self.first,self.rest,self.K,self.l,self.l1)

    def _matmul(self, x: torch.Tensor) -> torch.Tensor:
        is_vec = x.dim() == 1
        if is_vec:
            x = x.view(self.K+1, self.n, 1)
        else:
            x = x.view(self.K+1, self.n, -1)

        out = [self.l1 * torch.sparse.mm(self.first, x[0])]
        for i in range(self.K):
            out.append(self.l * torch.sparse.mm(self.rest, x[i+1]))
        out = torch.cat(out, dim=0)
        return out.squeeze(-1) if is_vec else out
    
    def _size(self):
        return (self.n*(self.K+1),self.n*(self.K+1))

class build_Lop(lo.LinearOperator):
    # def __init__(self, B_list: list[torch.Tensor]):
    def __init__(self, *B_list: torch.Tensor):
        #assert all(B.is_sparse for B in B_list)
        self.B_list = list(B_list)
        self.n =  torch.as_tensor((self.B_list[0]).shape[0], dtype=int) 
        self.K = torch.as_tensor(len(self.B_list), dtype=int)
        self.Kb = self.K+1
        super().__init__(*B_list)

    def _matmul(self, x):
        x = x.view(self.Kb, self.n, -1)  # (T, n, batch)
        out = torch.zeros_like(x)
        out[0] = x[0]
        for i in range(self.K):
            out[i+1] = torch.sparse.mm(self.B_list[i], x[i+1]) - x[i]
        return out.view(self.Kb * self.n, -1)
    
    
    def matmul_tranpose(self, x):
        x = x.view(self.Kb, self.n, -1)  # (T, n, batch)
        out = torch.zeros_like(x)
        out[self.K] = torch.sparse.mm(self.B_list[self.K - 1].T, x[self.K])
        for i in range(1, self.K):
            out[self.K - i] = torch.sparse.mm(self.B_list[self.K - i-1].T, x[self.K - i]) - x[self.K - i + 1]
        out[0] = x[0] - x[1]
        return out.view(self.Kb * self.n, -1)  # Always 2D

    
    def _size(self):
        return (self.n*self.Kb,self.n*self.Kb)
    

    def _solve(self, rhs: torch.Tensor, preconditioner=None):
        y = rhs.view(self.Kb, self.n, -1)  # (K, n, batch)
        out = torch.zeros_like(y)
        out[0]=y[0]
        for i in range(1,self.Kb):
            # print(f"Solving block {i}/{self.Kb-1} with sparse LU...")
            A_i = self.B_list[i-1]
            b_i = y[i] + out[i - 1]

            A_scipy = torch_sparse_to_scipy(A_i)
            solver = splu(A_scipy)
            x_np = solver.solve(b_i.cpu().numpy())
            out[i] = torch.from_numpy(x_np).to(rhs.dtype).to(rhs.device)
            
        
        return out.view(-1, y.shape[-1]) if y.shape[-1] > 1 else out.view(-1)





class build_Lop_all(lo.LinearOperator):
    # def __init__(self, B_list: list[torch.Tensor]):
    def __init__(self, *B_list: torch.Tensor):
        #assert all(B.is_sparse for B in B_list)
        self.B_list = list(B_list)
        self.n =  torch.as_tensor((self.B_list[0]).shape[0], dtype=int) 
        self.K = torch.as_tensor(len(self.B_list), dtype=int)
        self.Kb = self.K
        self.lu_list=[]
        super().__init__(*B_list)

    def _matmul(self, x):
        is_vec = x.dim() == 1
        x = x.view(self.Kb, self.n, -1)  # (T, n, batch)
        out = torch.zeros_like(x)
        out = [torch.sparse.mm(self.B_list[0], x[0])]
        for i in range(1,self.K):
            out.append(torch.sparse.mm(self.B_list[i], x[i]) - x[i-1])
        out = torch.cat(out, dim=0)
        return out.squeeze(-1) if is_vec else out
    
    
    def _matmul_tranpose(self, x):
        is_vec = x.dim() == 1
        x = x.view(self.Kb, self.n, -1)  # (T, n, batch)
        out = torch.zeros_like(x)
        out=[torch.sparse.mm(self.B_list[self.K - 1].T, x[self.K-1])]
        for i in range(self.K-2,-1,-1):
            out.append(torch.sparse.mm(self.B_list[i].T, x[i]) - x[i + 1])
        out = torch.cat(list(reversed(out)), dim=0)
        return out.squeeze(-1) if is_vec else out
    
    def make_lu(self):
        out=[]
        for i in range(len(self.B_list)):
            print(f"Computing LU block {i+1}/{len(self.B_list)}...")
            A_i = self.B_list[i]
            A_scipy = torch_sparse_to_scipy(A_i)
            solver = splu(A_scipy)
            out.append(solver)
        return out 


    def _solve(self, rhs: torch.Tensor, preconditioner=None):
        is_vec = rhs.dim() == 1
        y = rhs.view(self.Kb, self.n, -1)  # (K, n, batch)
        if len(self.lu_list) == 0:
            self.lu_list = self.make_lu()
        
        out=[]
        for i in range(self.Kb):
            # print(f"Solving block {i}/{self.Kb-1} with sparse LU...")
            if i==0:
                b_i = y[i]
            else:
                b_i = y[i] + out[i - 1]
            solver = self.lu_list[i]
            x_np = solver.solve(b_i.cpu().numpy())
            x_np = torch.from_numpy(x_np).to(rhs.dtype).to(rhs.device)
            out.append(x_np.reshape(b_i.shape))
        out = torch.cat(out, dim=0)
        
        return out.squeeze(-1) if is_vec else out
    
    def _size(self):
        return (self.n*self.Kb,self.n*self.Kb)




#%%

def Id(N,scipy=False):
    if scipy:
        return sp.eye(N)
    indices = torch.arange(N)
    indices = torch.stack([indices, indices])  # shape: [2, N]
    values = torch.ones(N) # All diagonal values are 1
    I_n = torch.sparse_coo_tensor(indices, values, size=(N, N), dtype=torch.float64) # identity matrix in sparse format
    return I_n

def build_list_gamma(R,B,Cmh,scaleAdv,κ,λ=1.,l1=1.,scipy=False):
    Gamma = []
    I_n = Id(R.shape[0],scipy)
    poly = κ**2 * I_n + R
    B_scale = [B[i]*scaleAdv for i in range(len(B))]   ## scale the advection matrix by scaleAdv4
    term = I_n + l1 * (poly + Cmh @ B_scale[0] @ Cmh)
    Gamma.append(term)
    for i in range(1,len(B)):
        # Ensure poly is sparse and exponentiate correctly
        term = I_n + λ * (poly + Cmh @ B_scale[i] @ Cmh)
        Gamma.append(term)
    
    return Gamma


def build_gamma_diff(R,κ,λ=1.0,scipy=False):
    I_n = Id(R.shape[0],scipy)
    poly = κ**2 * I_n + R
    return [I_n + λ * poly]


def tau_calc(κ,α):
    return ((1/(4*np.pi*κ**(2*(2*α-1))))*(1/(2*α-1)))**0.5

## multiply (1.0/np.sqrt(λ))
def build_fdt_m1(R,κ,scipy=False):
    tau=tau_calc(κ,1.0)
    return tau*(κ**2 * Id(R.shape[0],scipy) + R)

## Multiply (1.0/λ)
def build_fdt_m2(R,κ,scipy=False):
    tau=tau_calc(κ,1.0)
    return (tau**2)*(κ**4 * Id(R.shape[0],scipy) + 2*κ**2 * R + R @ R)

def build_logdet_gammat_gamma_op(gamma_i):
    gammat_i = gamma_i.transpose(0, 1)
    gammat_gamma_i = torch.sparse.mm(gammat_i, gamma_i)
    gammat_gamma_op_i = SparseLinearOperator(gammat_gamma_i)
    return gammat_gamma_op_i.logdet()


#%%
