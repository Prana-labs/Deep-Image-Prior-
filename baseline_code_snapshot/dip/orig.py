"""Read-only access to the original code bases.

Both repositories call their model package `models` (and Ulyanov's also `utils`), so they are
imported under private aliases. `original_repo/code/utils` has no __init__.py (namespace
package), so a synthetic package module with __path__ is used for it.
"""
import importlib
import importlib.util
import os
import sys
import types

sys.dont_write_bytecode = True


def project_root():
    """Folder that contains original_repo/, reference_repos/ and improved_DIP/."""
    return os.environ.get("DIP_ROOT",
                          os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def _pkg(alias, pkg_dir):
    if alias in sys.modules:
        return sys.modules[alias]
    init = os.path.join(pkg_dir, "__init__.py")
    if os.path.exists(init):
        spec = importlib.util.spec_from_file_location(alias, init, submodule_search_locations=[pkg_dir])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
    else:
        mod = types.ModuleType(alias)
        mod.__path__ = [pkg_dir]
        sys.modules[alias] = mod
    return mod


def shi_models():
    """original_repo/code/models  (decoder, SpectralNorm, gaussian, MeanOnlyBatchNorm, ...)."""
    return _pkg("shi_models", os.path.join(project_root(), "original_repo", "code", "models"))


def shi_common():
    shi_models()
    return importlib.import_module("shi_models.common")


def shi_utils(name):
    """original_repo/code/utils/<name>.py, e.g. 'measure_utils', 'common_utils'."""
    _pkg("shi_utils", os.path.join(project_root(), "original_repo", "code", "utils"))
    return importlib.import_module("shi_utils." + name)


def uly_models():
    """reference_repos/deep-image-prior/models (Ulyanov et al.)."""
    return _pkg("uly_models", os.path.join(project_root(), "reference_repos", "deep-image-prior", "models"))


def uly_utils(name):
    _pkg("uly_utils", os.path.join(project_root(), "reference_repos", "deep-image-prior", "utils"))
    return importlib.import_module("uly_utils." + name)
