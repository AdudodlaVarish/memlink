# Results

- [Current three-mode benchmark, method, and findings](end-to-end.md)
- [Raw end-to-end runs](rtx4060-wsl2-end-to-end.json) and [Nsight API counts](rtx4060-wsl2-nsys-api-counts.json)
- Depth-two pipeline benchmark: [report](pipeline.md), [raw runs](rtx4060-wsl2-pipeline.json), [size sweep](rtx4060-wsl2-pipeline-size-sweep.json), and [Nsight summary](rtx4060-wsl2-pipeline-nsys.json)
- Dependency-free chart refresh: `python3 bench/plot_pipeline.py`
- [Event IPC tests and earlier same-process results](cuda-ipc-events.md)
- [Historical staged and IPC probe data](rtx4060-wsl2.json), [ptrace smoke data](rtx4060-wsl2-ptrace-smoke.json)

Results are specific to the RTX 4060 Laptop GPU under WSL2. Native Linux validation remains open.
