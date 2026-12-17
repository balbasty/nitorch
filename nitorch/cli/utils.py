"""Helpers shared by command-line tools."""
import warnings
import torch


def setup_device(device='cpu', ndevice=None, *, strict=True,
                 torch_string=False, allow_mps=False):
    """Return the torch device requested on the command line.

    Parameters
    ----------
    device : {'cpu', 'gpu'} or str, default='cpu'
        Device type, as parsed by the `--cpu`/`--gpu` options.
        If `torch_string`, any string understood by `torch.device`
        (e.g. 'cpu', 'cuda', 'cuda:1').
    ndevice : int, optional
        If 'cpu': number of threads (`torch.set_num_threads`; not set if
        falsy). If 'gpu': CUDA device index (default device if None).
        Ignored if `torch_string`.
    strict : bool, default=True
        If True, `device` must be 'cpu' or 'gpu' (AssertionError otherwise).
        If False, any value other than 'cpu' is treated as 'gpu'.
    torch_string : bool, default=False
        Interpret `device` as a torch device string.
    allow_mps : bool, default=False
        Only for commands that run on the Apple GPU (mps). If True and
        CUDA is not available, a GPU request uses mps when it is there.
        If False, a GPU request falls back to the CPU with a warning,
        even when mps is there.

    Returns
    -------
    device : torch.device
        If CUDA is not available, a CUDA device falls back to the Apple
        GPU (mps) if `allow_mps` and there is one, else to the CPU with
        a warning. The CUDA index is ignored on mps.
    """
    if torch_string:
        if device.startswith('cuda') and not torch.cuda.is_available():
            return _gpu_fallback(allow_mps)
        return torch.device(device)

    if device == 'gpu' and not torch.cuda.is_available():
        fallback = _gpu_fallback(allow_mps)
        if fallback.type == 'mps':
            return fallback
        device, ndevice = 'cpu', None
    if device == 'cpu':
        if ndevice:
            torch.set_num_threads(ndevice)
        return torch.device('cpu')
    if strict:
        assert device == 'gpu'
    if ndevice is not None:
        return torch.device(f'cuda:{ndevice}')
    return torch.device('cuda')


def _gpu_fallback(allow_mps):
    """Device for a GPU request when CUDA is missing: the Apple GPU (mps)
    if `allow_mps` and there is one, else the CPU (with a warning).
    Torch older than 1.12 has no `torch.backends.mps`: that means no mps."""
    mps_backend = getattr(torch.backends, 'mps', None)
    if allow_mps and mps_backend is not None and mps_backend.is_available():
        return torch.device('mps')
    warnings.warn('CUDA not available. Switching to CPU.')
    return torch.device('cpu')
