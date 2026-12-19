# R24 active flag reset

仅清零min(capacity,current_total_rows)个fragment对应的Tile/Act标志，ActFlag仍从capacity*32起；大负载执行原完整循环。每个fragment至少一行，覆盖当前全部依赖；原数学、流水、SHMEM和SyncAll保持。

CPU与独立编译证据已保存，设备结果见outcome.json。**未按范式验收**：在线版本/客户StaticKernel API及低BS整数P99仍待确认。本轮按用户授权少量代表用例测量；全78点为可选扩展。
