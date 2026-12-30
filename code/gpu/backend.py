"""Which implementation to use: the CUDA kernels (default) or plain PyTorch.

Set the environment variable HL_BACKEND=torch for the PyTorch version (euler_gpu.Mesh and
euler_gpu.EulerSolver); the default is the kernel version (euler_kernels.MeshK and EulerSolverK).
Both run the same algorithm.
"""
import os


def _torch():
    return os.environ.get("HL_BACKEND", "kernels").lower() == "torch"


def solver_class():
    if _torch():
        from euler_gpu import EulerSolver
        return EulerSolver
    from euler_kernels import EulerSolverK
    return EulerSolverK


NS_DEFAULT = "kernels"                             # lam_zp5 / lam_zm5 of 28 Dec were run with the PyTorch version


def ns_solver_class():
    """Laminar solver: ns_gpu.NSSolver (PyTorch) or ns_kernels.NSSolverK (CUDA kernels).
    HL_NS=torch or HL_NS=kernels selects one; HL_BACKEND=torch forces the PyTorch version."""
    if _torch() or os.environ.get("HL_NS", NS_DEFAULT).lower() == "torch":
        from ns_gpu import NSSolver
        return NSSolver
    from ns_kernels import NSSolverK
    return NSSolverK


def mesh_class():
    if _torch():
        from euler_gpu import Mesh
        return Mesh
    from euler_kernels import MeshK
    return MeshK
