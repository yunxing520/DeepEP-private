# R11 扫描固定shape预编译

两个case的BS88..512步长8，54点×2case×baseline/candidate，共216个bisheng库；原始完整输出、实际manifest与648个generated header SHA和binary SHA保存。固定source仍为R11 baseline/prefetch2与simd4/prefetch4，准备期间没有执行NPU性能工作。

**未按范式验收。** 这只是CPU编译准备；新增性能覆盖0点，不将216库算作216个测量点。在线revision、客户StaticKernel API、低BS P99整数偏差和full78性能扫描待完成。后续实际扫描保留逐rank/replay与冷缓存profiler并独立归档。
