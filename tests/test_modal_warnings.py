import importlib
import warnings

import modal.exception

import inference_lab.gpu.modal_launcher as launcher_module


def test_modal_server_warnings_cannot_reach_logs() -> None:
    """Regression: Modal warns "Your Modal token ak-... expires in 3h" via warnings.warn,
    which would print a visitor's token ID to our stderr. Importing the launcher must
    install a filter that suppresses it."""
    with warnings.catch_warnings(record=True) as caught:
        # pytest scopes/reset warning filters per phase, so re-run the module's import-time
        # filter inside this scope (as happens once at process start in production).
        warnings.resetwarnings()
        importlib.reload(launcher_module)
        warnings.warn_explicit(
            "Your Modal token ak-LEAKME expires in 3h",
            modal.exception.ServerWarning,
            "<modal-server>",
            0,
        )
    assert caught == []


def test_other_warnings_are_not_swallowed() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        importlib.reload(launcher_module)
        warnings.warn("something else", UserWarning, stacklevel=1)
    assert len(caught) == 1


def test_hf_cache_volume_mounts_outside_paths_the_engine_images_populate() -> None:
    # Modal refuses to mount over a non-empty dir; lmsysorg/sglang ships /root/.cache/huggingface.
    assert not launcher_module.HF_CACHE_DIR.startswith(("/root", "/home", "/usr", "/opt"))
    assert launcher_module.HF_CACHE_DIR == "/hf-cache"
