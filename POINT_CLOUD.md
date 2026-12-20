# 静态点云导航

NeuPAN 和 EXACT-MPPI 分别使用 Python 3.12 环境，二者需要不同版本的 SciPy。建议分别打开 PowerShell 窗口，避免环境变量互相影响。NeuPAN 推理权重已随代码提供。运行下列示例时请使用新的输出目录。

以下 PowerShell 命令从小组仓库根目录执行。新建同级上游检出，已有同名目录时使用干净副本，避免覆盖原来的工作。每种方法各用一个独立环境，可只执行所需的一段。上游版本与许可见 [SOURCES.md](SOURCES.md)。两份补丁各应用一次。

## EXACT-MPPI 提速版

```powershell
git -c core.autocrlf=false clone --no-checkout https://github.com/caseypen/EXACT-mppi.git ../EXACT-mppi
git -C ../EXACT-mppi -c core.autocrlf=false checkout --detach fcd3989eecb2f26e113dfe81ec192895301e558e
git -C ../EXACT-mppi -c core.autocrlf=false apply (Resolve-Path navlab/methods/exact_mppi/circle.patch).Path
py -3.12 -m venv tmp/pc-exact
$exact = './tmp/pc-exact/Scripts/python.exe'
& $exact -m pip install -r navlab/methods/exact_mppi/requirements.txt
$env:PYTHONPATH = (Resolve-Path ../EXACT-mppi/EXACT_MPPI_core).Path
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $exact -m unittest discover -s tests -p test_exact_circle.py -v
& $exact run.py demo --scene u_shape --seed 1000 --algorithm-seed 17 --method exact_mppi --profile paired --footprint circle --time-steps 15 --batch-size 1024 --cruise-fraction 0.75 --paired-margin 0.34 --steering-accel 1.5 --output results/runs/speed_demo
```

## NeuPAN

```powershell
git -c core.autocrlf=false clone --no-checkout https://github.com/hanruihua/NeuPAN.git ../NeuPAN
git -C ../NeuPAN -c core.autocrlf=false checkout --detach d225c3862654ade30ccd19455997f615a689a670
git -C ../NeuPAN -c core.autocrlf=false apply (Resolve-Path navlab/methods/neupan/robot.patch).Path
py -3.12 -m venv tmp/pc-neupan
$neu = './tmp/pc-neupan/Scripts/python.exe'
& $neu -m pip install -r navlab/methods/neupan/requirements.txt
$env:PYTHONPATH = (Resolve-Path ../NeuPAN).Path
$env:MPLBACKEND = 'Agg'
& $neu -m unittest discover -s tests -p test_neupan.py -v
& $neu run.py demo --method neupan --scene narrow --seed 1000 --output results/runs/neupan_narrow
```
