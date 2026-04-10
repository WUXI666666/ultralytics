# YOLO11-seg 龋齿分割消融实验

该目录提供了一个串行执行的消融实验流程：

1. baseline
2. + FreqEdgeEnhancer（频域高频增强思想）
3. + InterventionStableGate（干预稳定门控思想）
4. + SlimDirectionalBlock（轻量方向上下文建模）
5. + topology loss（邻域拓扑惩罚）
6. 组合模块（freq + gate + slim + topology）

## 运行

```bash
bash tools/ablation/run_caries_ablation.sh /path/to/caries.yaml 0 /path/to/instances_val.json
```

或直接：

```bash
python tools/ablation/run_caries_ablation.py \
  --data /path/to/caries.yaml \
  --device 0 \
  --annotation-json /path/to/instances_val.json
```

## 输出

默认输出到 `runs/caries_ablation/`：

- `ablation_results.json`
- `ablation_results.csv`
- `ablation_results.md`

表格字段包含：

- AP, AP50, AP75
- APs, APm, APl（当提供 `--annotation-json` 且 `pycocotools` 可用时）
- F1, Precision, Recall

> 注意：APs/APm/APl 依赖 COCO 格式标注与 `pycocotools`，否则会填充为 `nan`。
