R23启动脚本生成时，路径名替换误改了CLI路由参数，导致shortcut缺少adaptive依赖，16rank都在torch初始化前拒绝。旧记录0性能点、returncode1、原始输出已单独备份，不作为NPU收益。

本次仅补回--fragment-route-adaptive。真实launcher在host stubs下执行，四条完整命令逐个进入benchmark parser后才因本地缺torch停止；两route flags、冻结R22 adaptive control和1.5秒准备余量核对。候选内核、binary、Golden、MIX诊断不变。修正测量用新的retry1记录，仍未按范式验收。
