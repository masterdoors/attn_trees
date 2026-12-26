import os
import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

# Locate the scikit-learn package directory so that
# `from sklearn.utils._typedefs cimport ...` and
# `from sklearn.utils._bitset cimport ...` can be resolved by Cython.
try:
    import sklearn
    # Directory that *contains* the `sklearn` package
    sklearn_parent = os.path.dirname(os.path.dirname(sklearn.__file__))
except ImportError:
    sklearn_parent = None

include_paths = ["."]
if sklearn_parent is not None:
    include_paths.append(sklearn_parent)

# The Cython modules live in the `att_tree` package directory.
# Use the full dotted name so that Cython emits a single, consistent
# type prefix (`att_tree._splitter.SplitRecord` etc.) across modules.
PACKAGE = "att_tree"

module_names = [
    "_att_utils",
    "_att_criterion",
    "_att_splitter",
    "_att_partitioner",
    "_att_tree",
    "_att_quad_tree"
]

extensions = [
    Extension(
        name="att_tree._att_utils",
        sources=["_att_utils.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
    ),
    Extension(
        name="att_tree._att_quad_tree",
        sources=["_att_quad_tree.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
    ),    
    Extension(
        name="att_tree._att_criterion",
        sources=["_att_criterion.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
    ),
    Extension(
        name="att_tree._att_splitter",
        sources=["_att_splitter.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
    ),
    Extension(
        name="att_tree._att_partitioner",
        sources=["_att_partitioner.pyx"],
        depends=["_att_splitter.pxd"],   
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
    ),
    Extension(
        name="att_tree._att_tree",
        sources=["_att_tree.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
    ),
]
setup(
    name=PACKAGE,
    packages=[PACKAGE],
    ext_modules=cythonize(
        extensions,
        include_path=include_paths,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
            "nonecheck": False,
        },
        annotate=False,
    ),
)
