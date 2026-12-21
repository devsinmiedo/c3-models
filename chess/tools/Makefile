CC ?= gcc
CFLAGS ?= -O3 -funroll-loops -I../include -Wall -Wextra
SRC = ../src/c3_chess_model.c ../src/chess.c

.PHONY: all test eval clean

all: host_eval test_chess

host_eval: host_eval.c $(SRC)
	$(CC) $(CFLAGS) -o host_eval host_eval.c $(SRC) -lm

test_chess: ../tests/test_chess.c ../src/chess.c
	$(CC) $(CFLAGS) -o test_chess ../tests/test_chess.c ../src/chess.c

eval: host_eval
	./host_eval ../model/weights.bin

test: test_chess
	./test_chess

clean:
	rm -f host_eval test_chess
