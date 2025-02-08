# Parallel Algorithms

Three tasks from the Parallel Algorithms course: one in C++17 with `std::thread`, two in CUDA C++17.
Built on Fedora Linux with CUDA on an RTX 3050 (sm_86).

## Building

```sh
make            # build everything into build/
make run        # build and run all tasks (or run-srflp, run-pagerank, run-ap)
make SAN=1 run  # debug build into build/san/: ASan/UBSan for SRFLP, compute-sanitizer for the CUDA tasks
make clean      # remove build/
```

Run the binaries from the repo root, because they read their input from `data/` by relative path.

## Tasks

| Task | Tech | Description | Input |
|---|---|---|---|
| [SRFLP](tasks/SRFLP.cpp) | C++ threads | Single Row Facility Layout Problem, solved by parallel branch and bound | [SRFLP.txt](data/SRFLP.txt) |
| [PageRank](tasks/PageRank.cu) | CUDA, CUB | PageRank on a directed graph with 685k nodes and 7.6M edges | [PageRank.txt.xz](data/PageRank.txt.xz) |
| [AffinityPropagation](tasks/AffinityPropagation.cu) | CUDA, CUB | Affinity Propagation clustering of 10,000 images with 784 pixels each | [AffinityPropagation.csv](data/AffinityPropagation.csv) |

Results on the RTX 3050 laptop:

| Task | Result | Iterations | Time |
|---|---|---|---|
| SRFLP | optimal cost 4552 | – | 26 ms |
| PageRank | top node 272919 (rank 0.00928) | 39 | 480 ms |
| AffinityPropagation | 584 clusters | 49 | 1515 ms |

`data/PageRank.txt` (110 MB) is stored xz-compressed (6 MB). `make run-pagerank` unpacks it, or you can run `make data/PageRank.txt`.

## Structure

```
PA/
├── tasks/      # SRFLP.cpp, PageRank.cu, AffinityPropagation.cu
├── data/       # Input datasets
├── .gitignore
├── Makefile
└── README.md
```
