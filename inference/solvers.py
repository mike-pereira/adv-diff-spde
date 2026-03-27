
import torch
import numpy as np

#%%


##Custon CG

def pcg(A, b, M=None, x0=None, tol=1e-6, maxiter=1000, verbose=False):
    """
    Preconditioned Conjugate Gradient solver.

    Parameters
    ----------
    A : callable
        Function that computes A(x), the matrix-vector product.
    b : torch.Tensor
        Right-hand side (shape: N or N x batch_size)
    M : callable, optional
        Preconditioner, M(z) ~ A^{-1} z
    x0 : torch.Tensor, optional
        Initial guess
    tol : float
        Residual tolerance
    maxiter : int
        Maximum number of iterations
    verbose : bool
        Print residual norm per iteration

    Returns
    -------
    x : torch.Tensor
        Solution tensor
    """
    device = b.device
    dtype = b.dtype
    x = torch.zeros_like(b) if x0 is None else x0.clone()

    r = b - A(x).reshape(b.shape)
    norminit = torch.norm(r)
    if M is not None:
        z = M(r).reshape(r.shape)
    else:
        z = r.clone()
    p = z.clone()
    rz_old = torch.sum(r * z)

    for k in range(1, maxiter+1):
        Ap = A(p).reshape(p.shape)
        alpha = rz_old / torch.sum(p * Ap)

        x = x + alpha * p
        r = r - alpha * Ap
        resid = b - A(x).reshape(b.shape)
        res_norm = torch.norm(resid)
        if verbose:
            print(f"PCG iter {k}: residual {res_norm.item()/norminit:.3e}")

        if res_norm < tol:
            if verbose:
                print(f"PCG converged in {k} iterations")
            break

        if M is not None:
            z = M(r).reshape(r.shape)
        else:
            z = r.clone()
        

        rz_new = torch.sum(r * z)
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    return x

#%%

def gmres_givens(
    A, b, M=None, x0=None,
    tol=1e-6, maxiter=1000,
    restart=50,
    true_res_freq=10,
    verbose=False,
):

    b = b.reshape(-1)
    x = torch.zeros_like(b) if x0 is None else x0.reshape(-1).clone()

    normb = torch.norm(b)
    if normb == 0:
        return torch.zeros_like(b)

    total_iter = 0

    while total_iter < maxiter:

        # ---- TRUE residual (once per restart) ----
        r_true = b - A(x).reshape(-1)

        # preconditioned residual used by GMRES
        r = M(r_true).reshape(-1) if M else r_true.clone()

        beta = torch.norm(r)
        rel_res_internal = beta / normb

        if verbose:
            true_rel = torch.norm(r_true) / normb
            print(f"GMRES restart: internal={rel_res_internal:.3e}, true={true_rel:.3e}")
        
        rel_res_true = torch.norm(r_true)/normb
        if rel_res_true < tol:
            return x

        # Allocate
        V = []
        H = torch.zeros((restart+1, restart),
                        dtype=b.dtype,
                        device=b.device)

        cs = torch.zeros(restart, dtype=b.dtype, device=b.device)
        sn = torch.zeros(restart, dtype=b.dtype, device=b.device)

        g = torch.zeros(restart+1, dtype=b.dtype, device=b.device)
        g[0] = beta

        V.append(r / beta)

        for j in range(restart):

            total_iter += 1

            # ---- Arnoldi ----
            w = A(V[j]).reshape(-1)
            if M:
                w = M(w).reshape(-1)

            for i in range(j+1):
                H[i, j] = torch.dot(V[i], w)
                w -= H[i, j] * V[i]

            H[j+1, j] = torch.norm(w)

            if H[j+1, j] != 0:
                V.append(w / H[j+1, j])
            else:
                break

            # ---- Apply previous rotations ----
            for i in range(j):
                temp = cs[i]*H[i,j] + sn[i]*H[i+1,j]
                H[i+1,j] = -sn[i]*H[i,j] + cs[i]*H[i+1,j]
                H[i,j] = temp

            # ---- New Givens rotation ----
            denom = torch.sqrt(H[j,j]**2 + H[j+1,j]**2)
            cs[j] = H[j,j]/denom if denom != 0 else 1.0
            sn[j] = H[j+1,j]/denom if denom != 0 else 0.0

            H[j,j] = cs[j]*H[j,j] + sn[j]*H[j+1,j]
            H[j+1,j] = 0.0

            temp = cs[j]*g[j] + sn[j]*g[j+1]
            g[j+1] = -sn[j]*g[j] + cs[j]*g[j+1]
            g[j] = temp

            # ---- INTERNAL residual (free) ----
            rel_res_internal = torch.abs(g[j+1]) / normb

            # ---- Occasionally compute TRUE residual ----
            compute_true = (
                (total_iter % true_res_freq == 0)
            )

            if compute_true:
                y = torch.linalg.solve(H[:j+1,:j+1], g[:j+1])
                dx = sum(y[i]*V[i] for i in range(j+1))
                x_tmp = x + dx

                r_true = b - A(x_tmp).reshape(-1)
                rel_res_true = torch.norm(r_true)/normb
                if verbose:
                    print(
                        f"GMRES iter {total_iter}: "
                        f"internal={rel_res_internal:.3e}, "
                        f"true={rel_res_true:.3e}"
                    )
            elif verbose:
                print(
                    f"GMRES iter {total_iter}: "
                    f"internal={rel_res_internal:.3e}"
                )

            # ---- Convergence ----
            if rel_res_true < tol:
                y = torch.linalg.solve(H[:j+1,:j+1], g[:j+1])
                dx = sum(y[i]*V[i] for i in range(j+1))
                x += dx
                return x

            if total_iter >= maxiter:
                break

        # ---- Restart update ----
        k = j
        y = torch.linalg.solve(H[:k+1,:k+1], g[:k+1])
        dx = sum(y[i]*V[i] for i in range(k+1))
        x += dx

    return x






#%%

## Solve using Gauss-Siedel
def solve_GS(QpAAT,rhs,nbiter_max=100,tol=1e-3,verbose=True, initJacobi=False):
    rhs=rhs.reshape([np.prod(rhs.shape),1])
    r0=torch.norm(rhs)
    if initJacobi:
        x=QpAAT.diag_solve(rhs)
        res=rhs - QpAAT._matmul(x)
    else:
        x = 0. * rhs
        res=rhs.clone()
    res_norm=torch.norm(res)/r0
    if verbose:
        print(f"Solving using GS: Initial residuals {res_norm:.3e}")
    for i in range(nbiter_max):
        x = x + QpAAT.precond(res)
        res = rhs - QpAAT._matmul(x)
        res_norm=torch.norm(res)/r0
        if verbose:
            print(f"GS iter {i+1}: residual {res_norm:.3e}")
        if res_norm < tol:
            break
    return x.flatten()


## Solve with PCG
def solve_PCG(QpAAT,rhs,nbiter_max=100,tol=1e-3,verbose=True,initJacobi=False):
    rhs=rhs.reshape([np.prod(rhs.shape),1])
    r0=torch.norm(rhs)
    if initJacobi:
        x=QpAAT.diag_solve(rhs)
        res=rhs - QpAAT._matmul(x)
    else:
        x = 0. * rhs
        res=rhs.clone()
    res_norm=torch.norm(res)/r0
    if verbose:
        print(f"Solving using PCG: Initial residuals {res_norm:.3e}")
    x=pcg(
        A=QpAAT._matmul,   # operator matmul
        b=rhs,
        x0=x,
        M=QpAAT.precond,   # preconditioner
        tol=tol,
        maxiter=nbiter_max,
        verbose=verbose
    )
    return x.flatten()


## Solve with PCG
def solve_GMRES(QpAAT,rhs,nbiter_max=100,tol=1e-3,verbose=True,initJacobi=False,true_res_freq=10):
    rhs=rhs.reshape([np.prod(rhs.shape),1])
    r0=torch.norm(rhs)
    if initJacobi:
        x=QpAAT.diag_solve(rhs)
        res=rhs - QpAAT._matmul(x)
    else:
        x = 0. * rhs
        res=rhs.clone()
    res_norm=torch.norm(res)/r0
    if verbose:
        print(f"Solving using GMRES: Initial residuals {res_norm:.3e}")
    x=gmres_givens(
        A=QpAAT._matmul,   # operator matmul
        b=rhs,
        x0=x,
        M=QpAAT.precond,   # preconditioner
        tol=tol,
        maxiter=nbiter_max,
        verbose=verbose,
        true_res_freq=true_res_freq
    )
    return x.flatten()
# %%
