# APF

这里保留小组答辩版的静态人工势场控制器。基础版 `apf` 读取矩形真值，叠加目标引力与近障斥力，按差速底盘的速度和加速度限制输出指令。两种恢复策略共用 [停滞检测](recovery.py)。

- [apf_escape](../apf_escape/__init__.py) 在卡住时沿膨胀轮廓绕行。
- [apf_virtual](../apf_virtual/__init__.py) 利用真值角点构造可见图，切换临时目标。

未知地图实验使用 [lidar_cross](../lidar_cross/README.md)。它从激光回波估计表面和距离，将真值角点导航改为观测栅格上的边界探索。全图版保留原来的入口，便于做回归检查。
