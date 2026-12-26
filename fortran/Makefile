# make          with gfortran, for the processor; nothing else is needed. With BLAS=library that one multiplies the matrices instead of sgemm.F90
# make card     with NVIDIA's nvfortran (HPC SDK), for an NVIDIA card: the program is menard-card
# make cu       with gfortran and the CUDA functions of the C program (needs nvcc), for an NVIDIA card: menard-cu
# make test     the same small lesson in C and in Fortran (needs ../c/sweep and Python); MODEL=folder TEXTS=file PYTHON=python
# make test-card  the same on a card, for both versions, in 32 bits and with bfloat16 products (needs ../c/sweep-cuda)
FC    = gfortran
FLAGS = -O3 -march=native -fopenmp -fwrapv -fno-range-check -ffree-line-length-none -Wall -Wno-unused-dummy-argument -Wno-maybe-uninitialized
# vectors of 512 bits, if the processor has them; and matmul() uses the same product as everything else
WIDE  = $(shell $(CC) -march=native -dM -E -x c /dev/null 2> /dev/null | grep -q __AVX512F__ && echo -DWIDE_VECTORS -mprefer-vector-width=512)
ifdef BLAS
PRODUCT = $(BLAS)
else
PRODUCT = sgemm.F90
FLAGS += $(WIDE) -fexternal-blas -fblas-matmul-limit=16
endif
MODEL = ../models/SmolLM2-135M-Instruct
TEXTS = texts.jsonl
PYTHON = python3
PLAIN = ../data/eval/wikitext2_val_v1.txt
menard: basics.f90 block.f90 menard.f90 $(PRODUCT)
	$(FC) $(FLAGS) $^ -o $@
NVFLAGS = -O3 -cuda -gpu=ccnative -Mextend                             # code for the card in this machine; its tensor cores must know TF32 (since Ampere, 2020)
card: menard-card
menard-card: basics.f90 block_card.cuf card_step.inc menard.f90
	mkdir -p card && cd card && nvfortran $(NVFLAGS) -c ../basics.f90 && nvfortran $(NVFLAGS) -c ../block_card.cuf && \
	nvfortran $(NVFLAGS) -c ../menard.f90 && nvfortran $(NVFLAGS) -cudalib=cublas basics.o block_card.o menard.o -lblas -o ../$@
cu: menard-cu
menard-cu: basics.f90 block_cu.f90 menard.f90 sgemm.F90 ../c/ops_cuda.o ../c/quick_cuda.o ../c/attend_cuda.o
	mkdir -p cu && cd cu && $(FC) $(FLAGS) $(addprefix ../,$^) -lcublas -lcudart -lstdc++ -o ../$@      # in a folder of its own: other versions have other .mod files
../c/ops_cuda.o ../c/quick_cuda.o ../c/attend_cuda.o:
	$(MAKE) -C ../c $(notdir $@)
LESSON = $(MODEL) $(TEXTS) out/none --texts 6 --windows 32 --ordinary $(PLAIN) --tokens-to out/lesson.txt
SAME   = $(MODEL) $(TEXTS) out/c --texts 6 --steps 5 --windows 32 --blocks 2-4 --ordinary $(PLAIN)
test: menard
	mkdir -p out && ../c/sweep $(LESSON) && ../c/sweep $(SAME) | tail -n 5
	./menard $(MODEL) out/lesson.txt out/fortran 5 16 64 1e-3 1 2 4 1 | tail -n 4
	$(PYTHON) compare.py out/c out/fortran
test-card: menard-cu menard-card
	mkdir -p out && ../c/sweep $(LESSON)
	for w in exact brief; do ../c/sweep-cuda $(SAME) --$$w > out/c.log && for v in cu card; do ./menard-$$v $(MODEL) out/lesson.txt out/$$v 5 16 64 1e-3 1 2 4 1 $$w > out/$$v.log && echo "$$v, $$w:" && $(PYTHON) compare.py out/c out/$$v || exit 1; done; done
clean:
	rm -rf menard menard-card menard-cu *.mod card cu out
