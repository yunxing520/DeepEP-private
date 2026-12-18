# GPT 性能与可选核内打点固定测试

运行说明见 `experiments/megamoe/docs/gpt-acceptance-suite.md`。默认一次torchrun测试case3/case4、BS1/448、balanced/P90共8个性能用例；显式添加 `--diagnostics case3` 在同一次设备锁内追加4个打点场景。

本副本保留独立源码历史，来源为原DeepEP-gpt提交 `6790a8b4a390f51bf741d86a0a1aaf0eeadbdcd6` 的固定脚本与最新R32记录。独立基础提交为 `de67c8ab2f0bf45b5f623ec4dcc280841e14ba4d`。原仓库历史含超过GitHub单文件限额的历史数据，因此在新备份分支保存此副本，原分支及历史保留。

当前记录为suite-run5中断：完整性能0/8、打点0/4，未按范式验收。连续60秒健康空闲确认已通过9项脚本测试及Bash语法检查；冻结被测内核保持。suite-run6正在等待共享16卡，实际结果完成后补入本分支。未完成项包括完整8/4数据、在线范式revision、客户StaticKernel解释、低BS整数P90偏差和物理跨rank时钟解释。
