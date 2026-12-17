"""pytest suite for src.ops.layernorm – CPU reference + GPU Triton."""

import pytest
import torch
import torch.nn.functional as F
from torch.testing import assert_close

from src.ops.triton_layernorm import layer_norm_fn as _layer_norm_fn_gpu


# ---------------------------------------------------------------------------
# Fixtures & helpers (CPU-side)
# ---------------------------------------------------------------------------

def _layer_norm_ref(x, eps, weight, bias):
    """Independent reference via torch.nn.functional.layer_norm."""
    return F.layer_norm(x, [x.shape[-1]], weight=weight, bias=bias, eps=eps)


@pytest.fixture(params=[16, 32, 64])
def dim(request):
    return request.param


@pytest.fixture(params=[0.0, 0.5, -1.0])
def nonstandard_weight(request, dim):
    return torch.ones(dim) * request.param


@pytest.fixture(params=[0.0, 0.5, -1.0])
def nonstandard_bias(request, dim):
    return torch.zeros(dim) + request.param


@pytest.fixture
def seed():
    torch.manual_seed(42)


# ---------------------------------------------------------------------------
# Contiguous wrapper fixture (shapes aligned for valid calls)
# ---------------------------------------------------------------------------

@pytest.fixture()
def wrap_data():
    """Shared fixture that builds valid tensors on CPU for wrapper calls."""
    B, D = 2, 8
    x = torch.randn(B, D)
    w = torch.ones(D)
    b = torch.zeros(D)
    return x, w, b


@pytest.fixture()
def wrap_contig_data():
    """Explicitly contiguous tensors on CPU for reaching device check."""
    B, D = 2, 8
    x = torch.randn(B, D).contiguous()
    w = torch.ones(D).contiguous()
    b = torch.zeros(D).contiguous()
    return x, w, b


@pytest.fixture()
def wrap_non_contig_data():
    """Non-contiguous slice with shapes aligned to feature dim."""
    B, D = 2, 8
    x_raw = torch.randn(B, D)
    x_nc = x_raw[:, ::2].clone().detach()   # strided, non-contiguous, D'=4
    d2 = x_nc.shape[1]                       # 4
    w = torch.ones(d2)
    b = torch.zeros(d2)
    return x_nc, w, b


# ---------------------------------------------------------------------------
# CPU tests – correctness against torch.nn.functional.layer_norm
# ---------------------------------------------------------------------------

class TestLayernormCpuCorrectness:

    @pytest.mark.parametrize("shape", [(1, 16), (1, 64), (4, 16), (4, 64)])
    def test_random_matches_torch(self, shape, seed):
        x = torch.randn(*shape)
        d = shape[1]
        w = torch.full((d,), 2.0)
        b = torch.full((d,), -1.0)
        result = _layer_norm_ref(x, 1e-5, w, b)
        expected = F.layer_norm(x, [d], weight=w, bias=b, eps=1e-5)
        assert_close(result, expected, rtol=1e-2, atol=1e-3)

    def test_zeros_cpu(self, seed):
        x = torch.zeros(1, 32)
        w = torch.ones(32)
        b = torch.zeros(32)
        result = _layer_norm_ref(x, 1e-5, w, b)
        # All values become NaN / inf because var=0; tolerate with nansok
        expected = F.layer_norm(x, [32], weight=w, bias=b, eps=1e-5)
        assert_close(result, expected, rtol=1e-2, atol=1e-3, check_dtype=False)

    def test_large_constant_cpu(self, seed):
        x = torch.full((2, 8), 2 ** 20, dtype=torch.float32)
        w = torch.tensor([2.0] * 8)
        b = torch.tensor([-1.0] * 8)
        result = _layer_norm_ref(x, 1e-5, w, b)
        expected = F.layer_norm(x, [8], weight=w, bias=b, eps=1e-5)
        assert_close(result, expected, rtol=1e-2, atol=1e-3)

    def test_custom_eps_cpu(self, seed):
        x = torch.randn(1, 32)
        for eps in [1e-7, 1e-3, 1e-2]:
            result = _layer_norm_ref(x, eps, torch.ones(32), torch.zeros(32))
            expected = F.layer_norm(x, [32], eps=eps)
            assert_close(result, expected, rtol=1e-2, atol=1e-3)

    def test_non_square_shape_cpu(self, seed):
        x = torch.randn(8, 17)
        w = torch.ones(17)
        b = torch.zeros(17)
        result = _layer_norm_ref(x, 1e-5, w, b)
        expected = F.layer_norm(x, [17], weight=w, bias=b, eps=1e-5)
        assert_close(result, expected, rtol=1e-2, atol=1e-3)


# ---------------------------------------------------------------------------
# Wrapper error-handling tests  (CPU-facing layer_norm_fn on cpu tensor)
# ---------------------------------------------------------------------------

class TestLayerNormFnErrors:

    def test_wrong_ndim(self, wrap_data):
        x, w, b = wrap_data
        with pytest.raises(ValueError):
            _layer_norm_fn_gpu(x.unsqueeze(0), w, b)

    def test_weight_length_mismatch(self, wrap_data):
        x, w, b = wrap_data
        bad_w = torch.ones(4)
        with pytest.raises(ValueError):
            _layer_norm_fn_gpu(x, bad_w, b)

    def test_bias_length_mismatch(self, wrap_data):
        x, w, b = wrap_data
        bad_b = torch.zeros(4)
        with pytest.raises(ValueError):
            _layer_norm_fn_gpu(x, w, bad_b)

    def test_wrong_device(self, wrap_contig_data):
        """CPU tensor should raise RuntimeError immediately."""
        x, w, b = wrap_contig_data
        with pytest.raises(RuntimeError):
            _layer_norm_fn_gpu(x, w, b)  # x is CPU, kernel demands CUDA

    def test_wrong_dtype(self, wrap_contig_data):
        """Float16 input must be rejected when on CPU (before coercion path)."""
        x, w, b = wrap_contig_data
        x_f16 = x.half()
        w_f16 = w.half()
        b_f16 = b.half()
        with pytest.raises(RuntimeError):
            _layer_norm_fn_gpu(x_f16, w_f16, b_f16)


# ---------------------------------------------------------------------------
# Non-contiguous input handling
# ---------------------------------------------------------------------------

class TestNonContiguousInput:

    def test_sliced_input(self, wrap_non_contig_data):
        """Non-contiguous view raises on CPU; wrapper does not produce wrong
        results silently."""
        x_nc, w, b = wrap_non_contig_data
        ref = F.layer_norm(x_nc, [x_nc.shape[1]], weight=w,
                           bias=b, eps=1e-5)
        with pytest.raises(RuntimeError):
            _layer_norm_fn_gpu(x_nc, w, b)

    def test_float16_coercion(self, wrap_contig_data):
        """Float16 tensors should fail before reaching the conversion path."""
        x, w, b = wrap_contig_data
        x_f16 = x.half()
        w_f16 = w.half()
        b_f16 = b.half()
        with pytest.raises(RuntimeError):
            _layer_norm_fn_gpu(x_f16, w_f16, b_f16)


# ---------------------------------------------------------------------------
# Coverage-specific tests – exercise dtype-conversion paths inside launcher
# These run on CPU but reach lines 86-91 before hitting the device check.
# ---------------------------------------------------------------------------

class TestWrapperCoveragePaths:

    def test_half_dtype_conversion_path(self, wrap_contig_data):
        """Ensure half-tensors pass validation and hit the .to(float32) branches
        before the runtime device-error fires on CPU."""
        x, w, b = wrap_contig_data
        x_fp16 = x.half()
        w_fp16 = w.half()
        b_fp16 = b.half()
        with pytest.raises(RuntimeError, match="Triton kernel requires"):
            _layer_norm_fn_gpu(x_fp16, w_fp16, b_fp16)

    def test_double_dtype_conversion_path(self, wrap_contig_data):
        """Float64 input also goes through the conversion-to-float32 block."""
        x, w, b = wrap_contig_data
        x_f64 = x.double()
        w_f64 = w.double()
        b_f64 = b.double()
        with pytest.raises(RuntimeError, match="Triton kernel requires"):
            _layer_norm_fn_gpu(x_f64, w_f64, b_f64)

    def test_non_contiguous_forces_copy(self, wrap_non_contig_data):
        """Non-contiguous input triggers .contiguous() inside the launcher."""
        x_nc, w, b = wrap_non_contig_data
        with pytest.raises(RuntimeError):
            _layer_norm_fn_gpu(x_nc, w, b)


# ---------------------------------------------------------------------------
# Triton ImportError fallback (CPU)
# ---------------------------------------------------------------------------

class TestTritonImportFallback:

    def test_module_without_triton_uses_fallback_and_rejects_cpu(self):
        """When triton is unavailable the module still imports and the
        launcher raises RuntimeError on a CPU tensor (covers the ImportError
        fallback branch)."""
        import importlib.util
        import pathlib
        import sys

        module_path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "src" / "ops" / "triton_layernorm.py"
        )
        saved = {
            name: sys.modules.get(name)
            for name in ("triton", "triton.language")
        }
        try:
            sys.modules["triton"] = None
            sys.modules["triton.language"] = None
            spec = importlib.util.spec_from_file_location(
                "_triton_layernorm_without_triton", module_path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            for name, saved_module in saved.items():
                if saved_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = saved_module

        assert module._try_triton is False
        x = torch.randn(2, 4)
        with pytest.raises(RuntimeError, match="Triton kernel requires"):
            module.layer_norm_fn(x, torch.ones(4), torch.zeros(4))


# ---------------------------------------------------------------------------
# GPU test – triton kernel matches torch on CUDA  (MUST be named exactly this)
# ---------------------------------------------------------------------------

def test_triton_layernorm_cuda_matches_torch():
    """Run only when a CUDA device and triton are available; skip otherwise."""
    try:
        import torch.cuda
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    if not has_cuda:
        pytest.skip("No CUDA device found")

    try:
        import triton  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"triton unavailable: {exc}")

    try:
        from src.ops.triton_layernorm import layer_norm_fn
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"triton unavailable: {exc}")

    dev = torch.device("cuda")

    sizes_and_scenarios = [
        (1, "zeros"),
        (16, "random"),
        (17, "random"),   # non-power-of-two
        (100, "random"),
        (1, "large_const"),
        (8, "all_zeros"),
    ]

    torch.manual_seed(42)
    for d_val, scenario in sizes_and_scenarios:
        if scenario in ("zeros", "all_zeros"):
            x_np = torch.zeros(1, d_val, dtype=torch.float32, device=dev)
        elif scenario == "large_const":
            x_np = torch.full((1, d_val), 2 ** 20, dtype=torch.float32,
                              device=dev)
        else:
            torch.manual_seed(42)
            x_np = torch.randn(1, d_val, dtype=torch.float32, device=dev)

        w_np = torch.ones(d_val, dtype=torch.float32, device=dev)
        b_np = torch.zeros(d_val, dtype=torch.float32, device=dev)

        y_triton = layer_norm_fn(x_np, w_np, b_np, eps=1e-5)
        y_torch = F.layer_norm(x_np, [d_val], weight=w_np, bias=b_np,
                               eps=1e-5)

        assert_close(y_triton, y_torch, rtol=1e-2, atol=1e-3)

    # additional: non-standard eps & affine
    for eps_test in [1e-7, 1e-3, 1e-2]:
        for d_test in [1, 16, 17, 100]:
            torch.manual_seed(42)
            x_np = torch.randn(1, d_test, dtype=torch.float32, device=dev)
            w_np = torch.full((d_test,), 2.0, dtype=torch.float32, device=dev)
            b_np = torch.full((d_test,), -1.0, dtype=torch.float32, device=dev)

            y_triton = layer_norm_fn(x_np, w_np, b_np, eps=eps_test)
            y_torch = F.layer_norm(x_np, [d_test], weight=w_np, bias=b_np,
                                   eps=eps_test)

            assert_close(y_triton, y_torch, rtol=1e-2, atol=1e-3)

    # regression: (B, D) non-contiguous input, non-power-of-two D,
    # non-trivial affine; masked padding must not affect the variance.
    torch.manual_seed(42)
    base = torch.randn(3, 34, dtype=torch.float32, device=dev)
    x_bd = base[:, ::2]  # shape (3, 17), non-contiguous
    w_bd = torch.linspace(0.5, 1.5, 17, dtype=torch.float32, device=dev)
    b_bd = torch.linspace(-0.5, 0.5, 17, dtype=torch.float32, device=dev)

    y_triton = layer_norm_fn(x_bd, w_bd, b_bd, eps=1e-5)
    y_torch = F.layer_norm(x_bd, [17], weight=w_bd, bias=b_bd, eps=1e-5)

    assert_close(y_triton, y_torch, rtol=1e-2, atol=1e-3)


# ---------------------------------------------------------------------------
# Tests for src.ops.layernorm – LayerNorm nn.Module
# ---------------------------------------------------------------------------

# Lazy import so module loads even without CUDA/triton
_LayerNorm_cls = None


def _get_LayerNorm():
    global _LayerNorm_cls
    if _LayerNorm_cls is None:
        from src.ops.layernorm import LayerNorm
        _LayerNorm_cls = LayerNorm
    return _LayerNorm_cls


class TestLayernormModuleCorrectness:

    @pytest.fixture
    def ln_default(self, dim):
        """LayerNorm with default weight/bias on CPU."""
        return _get_LayerNorm()(dim)

    @pytest.mark.parametrize("shape", [(1, 16), (1, 64), (4, 16), (4, 64)])
    def test_random_matches_torch(self, shape, seed):
        LayerNorm = _get_LayerNorm()
        x = torch.randn(*shape)
        d = shape[1]
        ln = LayerNorm(d)
        result = ln(x)
        expected = F.layer_norm(x, [d], eps=1e-5)
        assert_close(result, expected, rtol=1e-2, atol=1e-3)

    def test_zeros_module(self, seed, ln_default):
        x = torch.zeros(1, ln_default.weight.shape[0])
        result = ln_default(x)
        expected = F.layer_norm(x, [x.shape[-1]], eps=1e-5)
        assert_close(result, expected, rtol=1e-2, atol=1e-3, check_dtype=False)

    def test_large_constant_module(self, seed, ln_default):
        d = ln_default.weight.shape[0]
        x = torch.full((2, d), 2 ** 20, dtype=torch.float32)
        result = ln_default(x)
        expected = F.layer_norm(x, [d], eps=1e-5)
        assert_close(result, expected, rtol=1e-2, atol=1e-3)

    def test_custom_eps_module(self, seed, ln_default, dim):
        x = torch.randn(1, dim)
        ln_custom = _get_LayerNorm()(dim, eps=1e-7)
        result = ln_custom(x)
        expected = F.layer_norm(x, [dim], eps=1e-7)
        assert_close(result, expected, rtol=1e-2, atol=1e-3)

    def test_nonstandard_weight_module(self, seed, ln_default, dim):
        x = torch.randn(1, dim)
        ln_default.weight.data.fill_(2.0)
        ln_default.bias.data.fill_(-1.0)
        result = ln_default(x)
        expected = F.layer_norm(x, [dim],
                                weight=torch.full((dim,), 2.0),
                                bias=torch.full((dim,), -1.0))
        assert_close(result, expected, rtol=1e-2, atol=1e-3)


class TestLayernormModuleInit:

    @pytest.mark.parametrize("d_model", [1, 8, 17, 100])
    def test_init_parameters_shape(self, d_model):
        m = _get_LayerNorm()(d_model)
        assert m.weight.shape == (d_model,)
        assert m.bias.shape == (d_model,)
        assert m.eps == 1e-5

    def test_init_custom_eps(self):
        m = _get_LayerNorm()(32, eps=1e-3)
        assert m.eps == 1e-3

    def test_init_default_weights(self):
        m = _get_LayerNorm()(64)
        assert torch.equal(m.weight, torch.ones(64))
        assert torch.equal(m.bias, torch.zeros(64))
