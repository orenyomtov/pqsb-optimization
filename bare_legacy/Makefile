# Direct-to-Miner Bare Legacy PQSB Solver Build (Apple Silicon Metal + ARMv8-Crypto CPU)

CXX      ?= clang++
METAL    ?= xcrun -sdk macosx metal
METALLIB ?= xcrun -sdk macosx metallib

# Discover libsecp256k1 via pkg-config, Homebrew (/opt/homebrew), or /usr/local
PKG_SECP_CFLAGS := $(shell pkg-config --cflags libsecp256k1 2>/dev/null)
PKG_SECP_LIBS   := $(shell pkg-config --libs libsecp256k1 2>/dev/null)

ifneq ($(strip $(PKG_SECP_LIBS)),)
  SECP256K1_CFLAGS ?= $(PKG_SECP_CFLAGS)
  SECP256K1_LIBS   ?= $(PKG_SECP_LIBS)
else ifneq ($(wildcard /opt/homebrew/include/secp256k1.h),)
  SECP256K1_CFLAGS ?= -I/opt/homebrew/include
  SECP256K1_LIBS   ?= -L/opt/homebrew/lib -lsecp256k1
else ifneq ($(wildcard /usr/local/include/secp256k1.h),)
  SECP256K1_CFLAGS ?= -I/usr/local/include
  SECP256K1_LIBS   ?= -L/usr/local/lib -lsecp256k1
else
  SECP256K1_CFLAGS ?=
  SECP256K1_LIBS   ?= -lsecp256k1
endif

CXXFLAGS := -O3 -std=c++17 -march=armv8-a+crypto -Wall -Wextra -Werror $(SECP256K1_CFLAGS)

.PHONY: all cpu gpu clean test

all: gpu cpu

gpu: legacy_hyper.metallib legacy_solver

cpu: legacy_cpu_solver

legacy_hyper.metallib: legacy_hyper.metal
	$(METAL) -O3 -Wall -Wextra -Werror -c $< -o legacy_hyper.air
	$(METALLIB) legacy_hyper.air -o $@
	rm -f legacy_hyper.air

legacy_solver: legacy_solver.mm
	$(CXX) $(CXXFLAGS) -fobjc-arc -framework Foundation -framework Metal $< $(SECP256K1_LIBS) -pthread -o $@

legacy_cpu_solver: legacy_cpu_solver.cpp
	$(CXX) $(CXXFLAGS) $< $(SECP256K1_LIBS) -pthread -o $@

test: all
	./legacy_solver --metallib legacy_hyper.metallib --mode probe
	python3 demo_legacy.py --profile k5-124b-cs --backend all
	python3 demo_legacy.py --profile k4-124b-cs --backend all
	python3 demo_legacy.py --profile k5-125b-cs --backend gpu

clean:
	rm -f legacy_hyper.air legacy_hyper.metallib legacy_solver legacy_cpu_solver
