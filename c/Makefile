# make            the programs for the processor (gcc or clang with OpenMP; nothing else is needed)
# make cuda       the same programs for an NVIDIA card (needs nvcc and cuBLAS)
# make test       both checks against PyTorch and the published tokenizers (needs Python); MODEL=folder
CC      = gcc
NVCC    = nvcc
CFLAGS  = -std=c11 -D_GNU_SOURCE -O3 -march=native -ffp-contract=fast -fno-math-errno -fno-trapping-math \
          -fopenmp -fPIC -Wall -Wextra
PYTHON  = python3
MODEL   = models/SmolLM2-135M-Instruct
MODELS  = block.o load.o rounding.o equation.o model.o tokenizer.o
SWEEP   = sweep.o states.o tests.o $(MODELS)
CUDALIB = -lcublas -lcudart -lstdc++

cpu: sweep say
cuda: sweep-cuda say-cuda
sweep: $(SWEEP) ops_cpu.o
	$(CC) -fopenmp $^ -lm -o $@
say: say.o learn.o states.o $(MODELS) ops_cpu.o
	$(CC) -fopenmp $^ -lm -o $@
sweep-cuda: $(SWEEP) ops_cuda.o
	$(CC) -fopenmp $^ $(CUDALIB) -lm -o $@
say-cuda: say.o learn.o states.o $(MODELS) ops_cuda.o
	$(CC) -fopenmp $^ $(CUDALIB) -lm -o $@
%.o: %.c block.h equation.h learn.h load.h model.h ops.h rounding.h states.h tests.h
	$(CC) $(CFLAGS) -c $< -o $@
tokenizer.o: unicode.h
ops_cuda.o: ops_cuda.cu ops.h
	$(NVCC) -O3 -Xcompiler -fPIC -c $< -o $@

libblock_cpu.so: block.o ops_cpu.o
	$(CC) -shared -fopenmp $^ -lm -o $@
libblock_cuda.so: block.o ops_cuda.o
	$(CC) -shared -fopenmp $^ $(CUDALIB) -lm -o $@
libequation_cpu.so: equation.o ops_cpu.o
	$(CC) -shared -fopenmp $^ -lm -o $@
libequation_cuda.so: equation.o ops_cuda.o
	$(CC) -shared -fopenmp $^ $(CUDALIB) -lm -o $@
libload.so: load.o rounding.o equation.o model.o block.o ops_cpu.o
	$(CC) -shared -fopenmp $^ -lm -o $@
libload_cuda.so: load.o rounding.o equation.o model.o block.o ops_cuda.o
	$(CC) -shared -fopenmp $^ $(CUDALIB) -lm -o $@
libtokenizer.so: tokenizer.o model.o
	$(CC) -shared -fopenmp $^ -lm -o $@
liblearn_cpu.so: learn.o states.o $(MODELS) ops_cpu.o
	$(CC) -shared -fopenmp $^ -lm -o $@
liblearn_cuda.so: learn.o states.o $(MODELS) ops_cuda.o
	$(CC) -shared -fopenmp $^ $(CUDALIB) -lm -o $@
test: say sweep libblock_cpu.so libequation_cpu.so libtokenizer.so libload.so liblearn_cpu.so
	$(PYTHON) test/block_against_torch.py ./libblock_cpu.so $(MODEL)
	$(PYTHON) test/experts_against_torch.py ./libblock_cpu.so
	$(PYTHON) test/equation_against_numpy.py ./libequation_cpu.so
	$(PYTHON) test/rounding_against_numpy.py ./libload.so
	$(PYTHON) test/packing_against_numpy.py ./libload.so
	$(PYTHON) test/brief_against_torch.py ./libblock_cpu.so
	$(PYTHON) test/feedback_against_numpy.py ./libload.so
	$(PYTHON) test/learn_against_torch.py ./liblearn_cpu.so $(MODEL) ../data/eval/wikitext2_val_v1.txt
	$(PYTHON) test/modules.py $(MODEL)
	$(PYTHON) test/restart.py $(MODEL)
	$(PYTHON) test/tokenizer_against_hf.py ./libtokenizer.so $(MODEL) ../data/quijote/pg2000.txt ../data/eval/wikitext2_val_v1.txt
test-cuda: libblock_cuda.so libequation_cuda.so libload_cuda.so liblearn_cuda.so
	$(PYTHON) test/block_against_torch.py ./libblock_cuda.so $(MODEL)
	$(PYTHON) test/experts_against_torch.py ./libblock_cuda.so
	$(PYTHON) test/equation_against_numpy.py ./libequation_cuda.so
	$(PYTHON) test/packing_against_numpy.py ./libload_cuda.so
	$(PYTHON) test/brief_against_torch.py ./libblock_cuda.so
	$(PYTHON) test/feedback_against_numpy.py ./libload_cuda.so
	$(PYTHON) test/learn_against_torch.py ./liblearn_cuda.so $(MODEL) ../data/eval/wikitext2_val_v1.txt
clean:
	rm -f *.o *.so sweep say sweep-cuda say-cuda
.PHONY: cpu cuda test test-cuda clean
