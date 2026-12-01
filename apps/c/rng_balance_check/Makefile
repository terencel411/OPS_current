#
# The following environment variables should be predefined:
#
# OPS_INSTALL_PATH
# OPS_COMPILER (gnu,intel,etc)
#

include $(OPS_INSTALL_PATH)/../makefiles/Makefile.common
include $(OPS_INSTALL_PATH)/../makefiles/Makefile.mpi
include $(OPS_INSTALL_PATH)/../makefiles/Makefile.cuda

CXXFLAGS := -O3 -march=native -fPIC -Wall -g -std=c++11 -fopenmp

HEADERS = rng_check_kernels.h

OTHER_FILES =
OPS_GENERATED = rng_check_ops.cpp
OPS_FILES = rng_check.cpp

APP=rng_check
MAIN_SRC=rng_check

include $(OPS_INSTALL_PATH)/../makefiles/Makefile.c_app_legacy
