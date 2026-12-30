"""Compile CUDA kernels at run time and launch them on PyTorch tensors, with what PyTorch ships:
the NVRTC compiler in torch/lib and the CUDA driver (nvcuda.dll / libcuda.so). No other package.

Kernels run in PyTorch's CUDA context on its default stream, so they are ordered with the tensor
operations around them. Arguments are tensors (passed as device pointers), ints (32 bit) and floats
(double). The tensors must stay alive until the kernel has run.
"""
import ctypes
import glob
import os
import sys

import torch


def _load():
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if sys.platform == "win32":
        cand = [f for f in glob.glob(os.path.join(lib, "nvrtc64_*.dll")) if "alt" not in f and "builtins" not in f]
        os.add_dll_directory(lib)
        nvrtc = ctypes.CDLL(sorted(cand)[-1])
        cu = ctypes.CDLL("nvcuda.dll")
    else:
        cand = glob.glob(os.path.join(lib, "libnvrtc.so*")) + glob.glob(os.path.join(lib, "..", "..", "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"))
        nvrtc = ctypes.CDLL(sorted(cand)[-1])
        cu = ctypes.CDLL("libcuda.so.1")
    return nvrtc, cu


class Module:
    def __init__(self, source, fmad=False):
        torch.zeros(1, device="cuda")                      # makes PyTorch's context current on this thread
        self.nvrtc, self.cu = nvrtc, cu = _load()
        vp, cp, ci, sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t
        nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(vp), cp, cp, ci, ctypes.POINTER(cp), ctypes.POINTER(cp)]
        nvrtc.nvrtcCompileProgram.argtypes = [vp, ci, ctypes.POINTER(cp)]
        nvrtc.nvrtcGetProgramLogSize.argtypes = [vp, ctypes.POINTER(sz)]
        nvrtc.nvrtcGetProgramLog.argtypes = [vp, cp]
        nvrtc.nvrtcGetPTXSize.argtypes = [vp, ctypes.POINTER(sz)]
        nvrtc.nvrtcGetPTX.argtypes = [vp, cp]
        cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(vp)]
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), cp]
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, cp]
        cu.cuLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, ctypes.POINTER(vp), ctypes.POINTER(vp)]
        prog = vp()
        self._chk(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"kernels.cu", 0, None, None), "nvrtcCreateProgram")
        cc = torch.cuda.get_device_capability(0)
        log = ""
        for arch in (f"sm_{cc[0]}{cc[1]}", None):
            opts = [b"--std=c++17", b"--fmad=true" if fmad else b"--fmad=false"]
            if arch:
                opts.append(f"--gpu-architecture={arch}".encode())
            arr = (cp * len(opts))(*opts)
            res = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
            n = sz()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
            buf = ctypes.create_string_buffer(n.value)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            log = buf.value.decode(errors="replace")
            if res == 0:
                break
        if res != 0:
            raise RuntimeError("CUDA compilation failed:\n" + log)
        n = sz()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(n))
        ptx = ctypes.create_string_buffer(n.value)
        nvrtc.nvrtcGetPTX(prog, ptx)
        ctx = vp()
        self._chk(cu.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            raise RuntimeError("no current CUDA context")
        self.mod = vp()
        self._chk(cu.cuModuleLoadData(ctypes.byref(self.mod), ptx.raw), "cuModuleLoadData")
        self.fn = {}

    @staticmethod
    def _chk(res, what):
        if res != 0:
            raise RuntimeError(f"{what} failed with CUDA error {res}")

    def function(self, name):
        if name not in self.fn:
            f = ctypes.c_void_p()
            self._chk(self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), f"cuModuleGetFunction({name})")
            self.fn[name] = f
        return self.fn[name]

    def launch(self, name, n, *args, block=256):
        """Run kernel `name` with n threads (grid of blocks of `block` threads)."""
        vals = []
        for a in args:
            if isinstance(a, torch.Tensor):
                vals.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, bool):
                vals.append(ctypes.c_int(int(a)))
            elif isinstance(a, int):
                vals.append(ctypes.c_int(a))
            else:
                vals.append(ctypes.c_double(float(a)))
        params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        grid = (int(n) + block - 1) // block
        self._chk(self.cu.cuLaunchKernel(self.function(name), grid, 1, 1, block, 1, 1, 0, None, params, None),
                  f"cuLaunchKernel({name})")
