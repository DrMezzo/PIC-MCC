CXX ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17

pic_mcc: pic_mcc.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f pic_mcc

.PHONY: clean
