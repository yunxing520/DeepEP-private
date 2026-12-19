# R7 credit prefetch Golden失败

case4 BS1→448→1全部eager和ACLGraph通过，48rank样本零误差。case3 BS1 eager 16rank也零误差，之后在变路由ACLGraph replay的`liquid_ep16.py:211`读取输出时返回`ACL stream synchronize failed, error code:507011`，日志记录模型执行失败。case3 BS448和第二次BS1尚未执行；整体Golden失败。

原始两个case完整console gzip、64rank eager样本、逐case状态、启动wrapper、首个异常、候选代码检查点和范式快照均保留。尚未证明具体根因，不把507011直接当成性能回退或已定位的死锁。候选仍在独立副本，主实现未应用。

**未按范式验收。** 精度/图验证失败后不进入正常冷缓存性能测量，因此没有本候选性能收益结论。case3变路由graph问题待定位；客户在线revision、StaticKernel特定API解释、BS1 P99离散与78点扫描也待完成。
