"""Weight resolution and loading for the vendored anatomix U-Net.

By default, callers must supply a local path to a pretrained ``.pth``
checkpoint (safe for offline/network-restricted environments such as HPC
clusters). Automatic download from the official anatomix HuggingFace Hub
distribution is available only as an explicit opt-in (``auto_download=True``).
See ``specs/001-anatomix-registration-features/research.md`` (decision 3).
"""

import os
import urllib.error
import urllib.parse
import urllib.request

import torch

#: Direct-download URL for the default, official (6M-parameter) checkpoint.
DEFAULT_URL = (
    'https://huggingface.co/neeldey/anatomix/resolve/main/anatomix.pth')

#: Direct-download URL for the `anatomix-dev-vit` 3D ViT checkpoint.
VIT_URL = (
    'https://huggingface.co/neeldey/anatomix/resolve/main/anatomix-dev-vit.pth')


class AnatomixWeightsError(RuntimeError):
    """Raised when anatomix pretrained weights cannot be resolved or loaded.

    Always carries a human-readable message naming the missing prerequisite
    and a remedy (spec.md FR-006, SC-005).
    """


def _default_cache_dir():
    """Return the local directory used to cache auto-downloaded weights."""
    try:
        import appdirs
        return appdirs.user_cache_dir('nitorch', 'nitorch')
    except ImportError:
        return os.path.join(os.path.expanduser('~'), '.cache', 'nitorch')


def _normalize_download_url(url):
    """Convert a HuggingFace Hub *web viewer* URL (`.../blob/...`) into its
    direct-download counterpart (`.../resolve/...`), unchanged otherwise.

    Lets a URL copy-pasted straight from the huggingface.co website (which
    points at an HTML viewer page, not the raw file) work as-is. Checks the
    URL's actual host (not a substring match against the whole URL, which
    would also (wrongly) rewrite e.g. `huggingface.co.evil.com` or
    `example.com/huggingface.co/...`).
    """
    host = urllib.parse.urlparse(url).netloc.lower()
    is_hf_host = host == 'huggingface.co' or host.endswith('.huggingface.co')
    if is_hf_host and '/blob/' in url:
        return url.replace('/blob/', '/resolve/', 1)
    return url


def _cache_filename_for_url(url):
    """Derive a local cache filename from a download URL's own basename
    (URL-decoded, e.g. `anatomix%2Bbrains.pth` -> `anatomix+brains.pth`)."""
    path = urllib.parse.urlparse(url).path
    return urllib.parse.unquote(os.path.basename(path))


def _download(url, cache_dir):
    """Download a checkpoint from an explicit URL, caching it locally.

    Plain HTTPS GET (no `huggingface_hub` dependency); works for any
    direct-download URL, not just the official anatomix distribution.

    Parameters
    ----------
    url : str
    cache_dir : str

    Returns
    -------
    str
        Local path to the downloaded (or already-cached) checkpoint.

    """
    url = _normalize_download_url(url)
    os.makedirs(cache_dir, exist_ok=True)
    filename = _cache_filename_for_url(url)
    local_path = os.path.join(cache_dir, filename)
    if os.path.isfile(local_path):
        print(f"Using cached anatomix weights at {local_path!r} "
              f"(downloaded from {url!r}).")
        return local_path

    print(f"Downloading anatomix weights from {url!r} to {local_path!r} ...")
    tmp_path = local_path + '.part'
    try:
        urllib.request.urlretrieve(url, tmp_path)
    except (urllib.error.URLError, OSError) as e:
        if os.path.isfile(tmp_path):
            os.remove(tmp_path)
        raise AnatomixWeightsError(
            f"Failed to download anatomix weights from {url!r}: {e}. "
            f"Check your network connection, or supply a local checkpoint "
            f"path via `weights_path` instead."
        ) from e
    os.replace(tmp_path, local_path)
    print("done.")
    return local_path


def resolve_weights_path(weights_path=None, auto_download=False,
                          url=None, cache_dir=None):
    """Resolve a local filesystem path to a usable anatomix checkpoint.

    Parameters
    ----------
    weights_path : str, optional
        Local path to a `.pth` checkpoint. Takes precedence over `url`/
        `auto_download` if given.
    auto_download : bool, default=False
        If `weights_path` is not given, opt into downloading a checkpoint.
        With no `url`, downloads the official, default `anatomix.pth`
        checkpoint (`DEFAULT_URL`).
    url : str, optional
        Explicit URL to download a (possibly non-default) checkpoint from
        (e.g. another variant published in the same or a different
        HuggingFace Hub repository). Implies `auto_download`. A
        huggingface.co "blob" (web viewer) URL is automatically converted
        to its direct-download "resolve" form.
    cache_dir : str, optional
        Directory to cache downloaded weights in. Defaults to a
        nitorch-specific user cache directory.

    Returns
    -------
    str
        A local filesystem path to a checkpoint file. Always printed
        (either "Using local anatomix weights at ..." or the download
        message from `_download`) so it's clear which weights are in use.

    Raises
    ------
    AnatomixWeightsError
        If neither a valid `weights_path` nor a successful download is
        available.

    """
    if weights_path is not None:
        if not os.path.isfile(weights_path):
            raise AnatomixWeightsError(
                f"anatomix weights path {weights_path!r} does not exist or "
                f"is not a file. Supply a valid local `.pth` checkpoint "
                f"path, or set `auto_download=True` (optionally with `url=`) "
                f"to fetch one automatically."
            )
        print(f"Using local anatomix weights at {weights_path!r}.")
        return weights_path

    if url is not None or auto_download:
        return _download(url or DEFAULT_URL, cache_dir or _default_cache_dir())

    raise AnatomixWeightsError(
        "No anatomix weights available: no `weights_path` was supplied and "
        "`auto_download` is False. Either pass a local path to a "
        "pretrained anatomix `.pth` checkpoint via `weights_path`, or set "
        "`auto_download=True` (optionally with `url=` to fetch a specific "
        "checkpoint) to download one automatically (requires network "
        "access)."
    )


def _flat_index_to_name_map(num_downs):
    """Map the upstream anatomix checkpoint's flat `nn.Sequential` layer
    indices to this package's named-module structure (`AnatomixUNet`).

    The upstream model is built as a single `nn.Sequential`, so its
    checkpoint keys look like `model.<index>.<param>`. This reproduces the
    exact index arithmetic of that builder (verified against the published
    `anatomix.pth` checkpoint's 115 keys): a 3-item stem
    (conv, norm, act), `num_downs` encoder levels of two (conv, norm, act)
    triples plus a (parameter-free) pool, a bottleneck of two triples, then
    `num_downs` decoder levels of a (parameter-free) upsample plus two
    triples, and a final bias-free output conv.
    """
    idx = 0
    name = {idx: 'stem.0', idx + 1: 'stem.1'}
    idx += 3
    for level in range(num_downs):
        name[idx] = f'encoders.{level}.conv1'
        name[idx + 1] = f'encoders.{level}.norm1'
        idx += 3
        name[idx] = f'encoders.{level}.conv2'
        name[idx + 1] = f'encoders.{level}.norm2'
        idx += 3
        idx += 1  # pool, no parameters
    name[idx] = 'bottleneck.conv1'
    name[idx + 1] = 'bottleneck.norm1'
    idx += 3
    name[idx] = 'bottleneck.conv2'
    name[idx + 1] = 'bottleneck.norm2'
    idx += 3
    for level in range(num_downs):
        idx += 1  # upsample, no parameters
        name[idx] = f'decoders.{level}.conv1'
        name[idx + 1] = f'decoders.{level}.norm1'
        idx += 3
        name[idx] = f'decoders.{level}.conv2'
        name[idx + 1] = f'decoders.{level}.norm2'
        idx += 3
    name[idx] = 'out_conv'
    return name


def _remap_flat_sequential_state_dict(state_dict, num_downs):
    """Translate a `model.<index>.<param>` state dict into this package's
    named-module keys, or return None if `state_dict` isn't in that format.
    """
    index_to_name = _flat_index_to_name_map(num_downs)
    remapped = {}
    for key, value in state_dict.items():
        if not key.startswith('model.'):
            return None
        flat_idx_str, _, param = key[len('model.'):].partition('.')
        try:
            flat_idx = int(flat_idx_str)
        except ValueError:
            return None
        if flat_idx not in index_to_name or not param:
            return None
        remapped[f'{index_to_name[flat_idx]}.{param}'] = value
    return remapped


def load_state_dict_into(model, weights_path):
    """Load a checkpoint's weights into `model` in place.

    Transparently strips a `_orig_mod.` prefix from state-dict keys, which
    `torch.compile()`-saved checkpoints (including some anatomix releases)
    may carry, and transparently remaps the upstream anatomix checkpoint's
    flat `nn.Sequential`-style keys (`model.<index>.<param>`) onto this
    package's named-module structure when a direct load fails (see
    `_flat_index_to_name_map`).

    Parameters
    ----------
    model : torch.nn.Module
    weights_path : str

    Raises
    ------
    AnatomixWeightsError
        If the checkpoint cannot be read, or its keys/shapes are
        incompatible with `model` (e.g. architecture parameters that don't
        match the checkpoint).

    """
    try:
        checkpoint = torch.load(weights_path, map_location='cpu')
    except Exception as e:
        raise AnatomixWeightsError(
            f"Failed to read anatomix checkpoint at {weights_path!r}: {e}. "
            f"The file may be corrupt or not a valid PyTorch checkpoint."
        ) from e

    state_dict = checkpoint.get('state_dict', checkpoint) \
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint \
        else checkpoint
    if not isinstance(state_dict, dict):
        raise AnatomixWeightsError(
            f"Checkpoint at {weights_path!r} does not contain a recognizable "
            f"state_dict (got a {type(state_dict).__name__})."
        )
    state_dict = {
        (k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k): v
        for k, v in state_dict.items()
    }

    try:
        model.load_state_dict(state_dict)
        return
    except RuntimeError as first_error:
        num_downs = getattr(model, 'num_downs', None)
        remapped = (_remap_flat_sequential_state_dict(state_dict, num_downs)
                    if num_downs is not None else None)
        if remapped is None:
            raise AnatomixWeightsError(
                f"Checkpoint at {weights_path!r} is incompatible with the "
                f"configured anatomix architecture (num_downs/ngf/output_nc/"
                f"norm/interp/pooling). Verify these match the checkpoint "
                f"you are loading. Original error: {first_error}"
            ) from first_error
        try:
            model.load_state_dict(remapped)
        except RuntimeError as second_error:
            raise AnatomixWeightsError(
                f"Checkpoint at {weights_path!r} looks like an upstream "
                f"anatomix checkpoint but does not match the configured "
                f"architecture (num_downs={num_downs}/ngf/output_nc/norm). "
                f"Verify these match the checkpoint you are loading. "
                f"Original error: {second_error}"
            ) from second_error


def load_vit_state_dict_into(model, weights_path):
    """Load a `anatomix-dev-vit` checkpoint's weights into `model` in place.

    Unlike the U-Net (`load_state_dict_into`), the published
    `anatomix-dev-vit` checkpoint's keys already match `AnatomixViT`'s
    wrapped `PrimusV2` structure exactly (verified: a strict
    `load_state_dict` succeeds with zero key/shape mismatches, see
    ``specs/003-anatomix-vit-preprocessing/research.md`` §4) once the
    checkpoint's keys are prefixed with `_primus.` (the attribute name
    `AnatomixViT` stores the wrapped upstream model under) -- no
    flat-`nn.Sequential`-style remapping is needed.

    Parameters
    ----------
    model : AnatomixViT
    weights_path : str

    Raises
    ------
    AnatomixWeightsError
        If the checkpoint cannot be read, or its keys/shapes are
        incompatible with `model`.

    """
    try:
        state_dict = torch.load(weights_path, map_location='cpu')
    except Exception as e:
        raise AnatomixWeightsError(
            f"Failed to read anatomix-dev-vit checkpoint at "
            f"{weights_path!r}: {e}. The file may be corrupt or not a "
            f"valid PyTorch checkpoint."
        ) from e

    if not isinstance(state_dict, dict):
        raise AnatomixWeightsError(
            f"Checkpoint at {weights_path!r} does not contain a "
            f"recognizable state_dict (got a {type(state_dict).__name__})."
        )
    state_dict = {
        (k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k): v
        for k, v in state_dict.items()
    }
    state_dict = {f'_primus.{k}': v for k, v in state_dict.items()}

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        raise AnatomixWeightsError(
            f"Checkpoint at {weights_path!r} is incompatible with the "
            f"anatomix-dev-vit architecture. Verify this is a genuine "
            f"anatomix-dev-vit checkpoint. Original error: {e}"
        ) from e
