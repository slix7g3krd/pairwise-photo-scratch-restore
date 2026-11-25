# pairwise-photo-scratch-restore

## 领域

游戏、图形与多媒体

## 主题

老照片划痕修复

## 说明

局部阈值、结构引导修复与分区上色。

初始状态下 `imaging/scratch_restore.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
