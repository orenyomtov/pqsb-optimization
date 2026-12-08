# Top-level Makefile for Practical Quantum Safe Bitcoin (Standard SegWit + Direct-to-Miner Bare Legacy)

.PHONY: all segwit bare_legacy test clean

all: segwit bare_legacy

segwit:
	$(MAKE) -C segwit all

bare_legacy:
	$(MAKE) -C bare_legacy all

test: all
	$(MAKE) -C segwit test
	$(MAKE) -C bare_legacy test

clean:
	$(MAKE) -C segwit clean
	$(MAKE) -C bare_legacy clean
