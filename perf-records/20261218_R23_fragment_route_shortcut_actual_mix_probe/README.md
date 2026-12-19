# R23 实际MIX分支诊断

独立插桩库在真正LiquidFragment MIX条件分支读取当前稳定ends；28 AIC、56 AIV各自向独立guard包围的slot记录1=split17/11或2=plain28。两case、16rank、1→2048→1，每个固定shape的同一ACLGraph更换路由，覆盖均衡/热点与40%阈值两侧。输出code和scale逐bit与所选原cached17/11或plain28控制比较，不读取bench load标签、不缓存历史选择。

384/384个rank/replay、32256次实际worker选择，分支计数={'1': 256, '2': 128}，失败=0，complete=True。原始JSON、日志、真实generated诊断源码/2SHA及候选patch保存。**未按范式验收。** 这是有插桩的分支/数学验证，不提供性能数字；正常性能入口无trace写入，冷缓存同场测量仍需独立完成。

归档恢复=False；首次归档因远端日志未上传而失败，原始脚本、traceback和空归档均保留。恢复模式只上传已完成日志、采集原始文件、逐项审计与备份，不再次执行NPU诊断。此前NPU命令返回码未持久化，记录为unknown，不补造0；完成证据来自两case的BEGIN/END/PASS和384份逐rank/replay/84worker结果。
