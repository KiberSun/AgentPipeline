"""Triton-accelerated LayerNorm – kernel and launcher."""

import torch

_try_triton = True
try:
    import triton
    import triton.language as tl
except ImportError:
    _try_triton = False


if _try_triton:

    @triton.jit
    def _layernorm_kernel(
        X_ptr, Y_ptr, W_ptr, B_ptr, mean_ptr,
        stride_x_row, stride_y_row, stride_w, stride_b, stride_mean,
        D, eps,
    ):
        """One-row-per-program-instance LayerNorm kernel with masking."""
        pid = tl.program_id(0)
        row_off = pid * stride_x_row
        cols = tl.arange(0, D)
        mask = cols < D

        x = tl.load(X_ptr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols * stride_w, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + cols * stride_b, mask=mask, other=0.0).to(tl.float32)

        m = tl.sum(x, axis=0) / D

        _x = x - m
        v = tl.sum(_x * _x, axis=0) / D

        if mean_ptr is not None:
            tl.store(mean_ptr + pid * stride_mean, m)

        inv_std = 1.0 / tl.sqrt(v + eps)
        y = (_x * inv_std) * w + b

        tl.store(Y_ptr + row_off + cols, y, mask=mask)


def layer_norm_fn(x, weight, bias, eps=1e-5):
    """Launch the Triton LayerNorm kernel on a CUDA device.

    Parameters
    ----------
    x : torch.Tensor
        2-D tensor of shape ``(B, D)``. Must be on CUDA. Float32 is required;
        other types are coerced automatically.
    weight : torch.Tensor
        Affine weight vector of length ``D``.
    bias : torch.Tensor
        Affine bias vector of length ``D``.
    eps : float
        Epsilon term added under the square root.

    Returns
    -------
    torch.Tensor
        Normalised output of the same shape and dtype as *x*.

    Raises
    ------
    ValueError
        If ``x`` is not 2-D or weight / bias lengths do not match ``D``.
    RuntimeError
        If the tensors are not on a CUDA device.
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2-D tensor, got {x.ndim}-D")
    _, d = x.shape
    w_len = len(weight) if isinstance(weight, torch.Tensor) else 0
    b_len = len(bias) if isinstance(bias, torch.Tensor) else 0
    if w_len != d:
        raise ValueError(f"weight length ({w_len}) must match feature dim ({d})")
    if b_len != d:
        raise ValueError(f"bias length ({b_len}) must match feature dim ({d})")

    dev = x.device
    if dev.type != "cuda":
        raise RuntimeError(f"Triton kernel requires CUDA device, got {dev}")

    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    if weight.dtype != torch.float32:
        weight = weight.to(torch.float32)
    if bias.dtype != torch.float32:
        bias = bias.to(torch.float32)

    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()

    y = torch.empty_like(x, dtype=torch.float32)

    B = x.shape[0]

    mean_buf = torch.empty(B, dtype=torch.float32, device=dev)

    _layernorm_kernel[(B,)](
        x_c, y, w_c, b_c, mean_buf,
        stride_x_row=x_c.stride(0),
        stride_y_row=y.stride(0),
        stride_w=w_c.stride(0),
        stride_b=b_c.stride(0),
        stride_mean=mean_buf.stride(0),
        D=d, eps=eps,
    )

    return y
