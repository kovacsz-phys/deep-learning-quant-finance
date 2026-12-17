import os
from pathlib import Path

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext


project_root = Path(__file__).parent.resolve()

cpp_root = Path(
    os.environ.get(
        "QUANT_FINANCE_CPP_DIR",
        Path.home() / "projects" / "quant-finance",
    )
).expanduser().resolve()

analytical_source = cpp_root / "src" / "heston_analytical.cpp"
include_directory = cpp_root / "include"

if not analytical_source.exists():
    raise FileNotFoundError(
        f"Heston analytical source not found: {analytical_source}"
    )

if not (include_directory / "quant" / "heston_analytical.hpp").exists():
    raise FileNotFoundError(
        f"Heston headers not found: {include_directory}"
    )

extension = Pybind11Extension(
    "quant_finance._heston_cpp",
    sources=[
        "cpp/heston_bindings.cpp",
        os.path.relpath(analytical_source, project_root),
    ],
    include_dirs=[str(include_directory)],
    cxx_std=20,
    extra_compile_args=["-O2", "-fopenmp"],
    extra_link_args=["-fopenmp"],
)

setup(
    ext_modules=[extension],
    cmdclass={"build_ext": build_ext},
)
