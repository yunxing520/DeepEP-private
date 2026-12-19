# 20261218_R6_current_metadata_checkpoint

R6 metadata差异已集成到当前0dd000fb隔离副本，保留HALF_QUANTUM、双producer就绪和硬件empty。动态/固定shape与benchmark一致传递metadata选择，默认关闭。小counts/base经SHMEM peer-pointer MTE3完成后发布sequence；bulk和return仍URMA。30项pytest回归与5项metadata模型/源码检查通过。首次宽泛unittest缺pytest的错误也保存，随后隔离venv安装pytest并通过实际packet C++检查。

35项相关CPU检查、4个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：隔离Golden1→448→1与冷缓存逐rank/replay快速点；在线标准/StaticKernel特定流程/BS1 P99/78点。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，02:41仍3380004。
