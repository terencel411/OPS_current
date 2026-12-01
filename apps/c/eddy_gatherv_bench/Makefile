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

HEADERS = eddy_gather_kernels.h

OTHER_FILES =
OPS_GENERATED = eddy_gather_ops.cpp
OPS_FILES = eddy_gather.cpp

APP=eddy_gather
MAIN_SRC=eddy_gather

include $(OPS_INSTALL_PATH)/../makefiles/Makefile.c_app_legacy
