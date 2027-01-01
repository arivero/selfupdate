# make            the programs for the processor (gcc or clang with OpenMP; nothing else is needed)
# make cuda       the same programs for an NVIDIA card (needs nvcc and cuBLAS)
# make speed      how fast is a training step here? (make speed-cuda: on a card)
# make test       both checks against PyTorch and the published tokenizers (needs Python); MODEL=folder
CC      = gcc
NVCC    = nvcc
ARCH    = native                                  # code for the card in this machine; all-major: for all kinds
CFLAGS  = -std=c11 -D_GNU_SOURCE -O3 -march=native -ffp-contract=fast -fno-math-errno -fno-trapping-math \
          -fopenmp -fPIC -Wall -Wextra
PYTHON  = python3
MODEL   = models/SmolLM2-135M-Instruct
MODELS  = block.o load.o rounding.o equation.o model.o tokenizer.o
SWEEP   = sweep.o polar.o quick.o states.o tests.o $(MODELS)
CUDALIB = -lcublas -lcudart -lstdc++

cpu: sweep say
cuda: sweep-cuda say-cuda
sweep: $(SWEEP) quick_cpu.o ops_cpu.o
	$(CC) -fopenmp $^ -lm -o $@
say: say.o learn.o states.o $(MODELS) ops_cpu.o
	$(CC) -fopenmp $^ -lm -o $@
sweep-cuda: $(SWEEP) quick_cuda.o attend_cuda.o ops_cuda.o
	$(CC) -fopenmp $^ $(CUDALIB) -lm -o $@
speed: speed.o block.o quick.o quick_cpu.o ops_cpu.o
	$(CC) -fopenmp $^ -lm -o $@
speed-cuda: speed.o block.o quick.o quick_cuda.o attend_cuda.o ops_cuda.o
	$(CC) -fopenmp $^ $(CUDALIB) -lm -o $@
say-cuda: say.o learn.o states.o $(MODELS) ops_cuda.o
	$(CC) -fopenmp $^ $(CUDALIB) -lm -o $@
%.o: %.c block.h equation.h learn.h load.h model.h ops.h polar.h quick.h rounding.h states.h tests.h
	$(CC) $(CFLAGS) -c $< -o $@
tokenizer.o: unicode.h
quick_cuda.o: quick_cuda.cu quick.h block.h
attend_cuda.o: attend_cuda.cu quick.h block.h
ops_cuda.o: ops_cuda.cu ops.h
ops_cuda.o quick_cuda.o attend_cuda.o:
	$(NVCC) -O3 -arch=$(strip $(ARCH)) -Xcompiler -fPIC -c $< -o $@

libblock_cpu.so: block.o polar.o quick.o quick_cpu.o ops_cpu.o
	$(CC) -shared -fopenmp $^ -lm -o $@
libblock_cuda.so: block.o polar.o quick.o quick_cuda.o attend_cuda.o ops_cuda.o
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
	$(PYTHON) test/polar_against_torch.py ./libblock_cpu.so
	$(PYTHON) test/equation_against_numpy.py ./libequation_cpu.so
	$(PYTHON) test/rounding_against_numpy.py ./libload.so
	$(PYTHON) test/packing_against_numpy.py ./libload.so
	$(PYTHON) test/brief_against_torch.py ./libblock_cpu.so
	$(PYTHON) test/feedback_against_numpy.py ./libload.so
	$(PYTHON) test/readers_against_numpy.py ./libload.so
	$(PYTHON) test/learn_against_torch.py ./liblearn_cpu.so $(MODEL) ../data/eval/wikitext2_val_v1.txt
	$(PYTHON) test/modules.py $(MODEL)
	$(PYTHON) test/told.py $(MODEL) ../data/squad/chats_smollm2.txt
	$(PYTHON) test/waiting.py $(MODEL)
	$(PYTHON) test/restart.py $(MODEL)
	$(PYTHON) test/asked.py $(MODEL) ../data/squad/chats_smollm2.txt
	$(PYTHON) test/inputs.py $(MODEL) ../data/squad/chats_smollm2.txt
	$(PYTHON) test/rows_against_hf.py $(MODEL) ../data/squad/chats_smollm2.txt
	$(PYTHON) test/base.py $(MODEL)
	$(PYTHON) test/shares.py $(MODEL)
	$(PYTHON) test/short_states.py $(MODEL) ../data/squad/chats_smollm2.txt
	$(PYTHON) test/begin.py $(MODEL) ../data/squad/chats_smollm2.txt
	$(PYTHON) test/second_round.py $(MODEL) ../data/squad/chats_smollm2.txt
	$(PYTHON) test/renew.py $(MODEL) ./sweep
	$(PYTHON) test/one_teacher.py $(MODEL) ./sweep
	$(PYTHON) test/measured_again.py $(MODEL)
	$(CC) $(CFLAGS) -ffunction-sections test/gaps.c model.c states.c ops_cpu.c -Wl,--gc-sections -lm -o gaps && OMP_NUM_THREADS=1 ./gaps
	$(PYTHON) test/quick_against_book.py $(MODEL) ../data/eval/wikitext2_val_v1.txt
	$(PYTHON) test/tokenizer_against_hf.py ./libtokenizer.so $(MODEL) ../data/quijote/pg2000.txt ../data/eval/wikitext2_val_v1.txt
test-cuda: sweep-cuda say-cuda libblock_cuda.so libequation_cuda.so libload_cuda.so libload.so liblearn_cuda.so
	$(PYTHON) test/block_against_torch.py ./libblock_cuda.so $(MODEL)
	$(PYTHON) test/experts_against_torch.py ./libblock_cuda.so
	$(PYTHON) test/polar_against_torch.py ./libblock_cuda.so
	$(PYTHON) test/equation_against_numpy.py ./libequation_cuda.so
	$(PYTHON) test/packing_against_numpy.py ./libload_cuda.so
	$(PYTHON) test/brief_against_torch.py ./libblock_cuda.so
	$(PYTHON) test/feedback_against_numpy.py ./libload_cuda.so
	$(PYTHON) test/readers_against_numpy.py ./libload_cuda.so
	$(PYTHON) test/rounding_on_card.py ./libload_cuda.so ./libload.so
	$(PYTHON) test/learn_against_torch.py ./liblearn_cuda.so $(MODEL) ../data/eval/wikitext2_val_v1.txt
	LEARN_IN_MAIN_MEMORY=1 $(PYTHON) test/learn_against_torch.py ./liblearn_cuda.so $(MODEL) ../data/eval/wikitext2_val_v1.txt
	$(PYTHON) test/told.py $(MODEL) ../data/squad/chats_smollm2.txt ./say-cuda
	AT_ONCE=1 $(PYTHON) test/waiting.py $(MODEL) ./say-cuda
	$(PYTHON) test/quick_against_book.py $(MODEL) ../data/eval/wikitext2_val_v1.txt ./sweep-cuda
	$(PYTHON) test/inputs.py $(MODEL) ../data/squad/chats_smollm2.txt ./sweep-cuda
	$(PYTHON) test/rows_against_hf.py $(MODEL) ../data/squad/chats_smollm2.txt ./sweep-cuda
	$(PYTHON) test/base.py $(MODEL) ./sweep-cuda ./say-cuda
	$(PYTHON) test/shares.py $(MODEL) ./sweep-cuda
	$(PYTHON) test/short_states.py $(MODEL) ../data/squad/chats_smollm2.txt ./sweep-cuda
	$(PYTHON) test/begin.py $(MODEL) ../data/squad/chats_smollm2.txt ./sweep-cuda
	$(PYTHON) test/second_round.py $(MODEL) ../data/squad/chats_smollm2.txt ./sweep-cuda
	$(PYTHON) test/renew.py $(MODEL) ./sweep-cuda
	$(PYTHON) test/one_teacher.py $(MODEL) ./sweep-cuda
	$(PYTHON) test/measured_again.py $(MODEL) ./sweep-cuda
clean:
	rm -f *.o *.so sweep say speed sweep-cuda say-cuda speed-cuda
.PHONY: cpu cuda test test-cuda clean
