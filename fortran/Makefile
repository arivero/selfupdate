# make          with gfortran and a BLAS library, for the processor
# make test     the same small lesson in C and in Fortran (needs ../c/sweep and Python); MODEL=folder TEXTS=file
FC    = gfortran
FLAGS = -O3 -march=native -fopenmp -fwrapv -fno-range-check -ffree-line-length-none -Wall -Wno-unused-dummy-argument -Wno-maybe-uninitialized
BLAS  = $(firstword $(wildcard /usr/lib/x86_64-linux-gnu/libopenblas.so /usr/lib/x86_64-linux-gnu/libopenblas.so.0) -lblas)
MODEL = ../models/SmolLM2-135M-Instruct
TEXTS = texts.jsonl
PLAIN = ../data/eval/wikitext2_val_v1.txt
menard: menard.f90
	$(FC) $(FLAGS) $< $(BLAS) -o $@
test: menard
	mkdir -p out
	../c/sweep $(MODEL) $(TEXTS) out/none --texts 6 --windows 32 --ordinary $(PLAIN) --tokens-to out/lesson.txt
	../c/sweep $(MODEL) $(TEXTS) out/c --texts 6 --steps 5 --windows 32 --blocks 2-4 --ordinary $(PLAIN) | tail -n 5
	./menard $(MODEL) out/lesson.txt out/fortran 5 16 64 1e-3 1 2 4 1 | tail -n 4
	python3 compare.py out/c out/fortran
clean:
	rm -rf menard *.mod out
