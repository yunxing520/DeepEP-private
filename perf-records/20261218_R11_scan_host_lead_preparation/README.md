# R11后续扫描主机准备余量

# R11 后续扫描的主机准备余量

仅移植R22已经红绿验证的benchmark参数：默认仍200000us，后续扫描的两arm显式1500000us。R11候选内核、静态binary/header、原ClockAlign SHA、图内L2/activation/ICache/A5/算子顺序、严格raw保护、逐rank/replay统计均不变。旧六批200000us测量保持原记录；新批按自己同场baseline比较，不跨批合成延迟。

1. 复用R22三项benchmark测试，对未修改R11保存3 RED；不重测未修改的时钟内核。
2. 移植参数/前置范围检查/ClockAlign调用/environment记录，仅修改隔离R11 benchmark；脚本显式设置两arm余量，保存3 GREEN。
3. 记录原/新benchmark及不变ClockAlign SHA；远端仅上传benchmark和扫描驱动，不启动编译或NPU测试。
4. 新批finalizer核对原始日志SHA、每rank环境余量与所有原始A5保护；candidate副本覆盖实际benchmark。
5. 每新批代码、原始profile/样本/标准快照/新余量/验收缺项同次Git，失败即停止。协议准备本身无新NPU数据，未按范式验收。

复用R22原三项检查，3 RED→3 GREEN；原ClockAlign字节SHA一致。远端benchmark和驱动SHA逐一核对。未编译、未执行NPU，未产生性能数字。新批两arm显式1500000us，所有原始A5进入/放行/完成保护不变；新旧批各用自己的同场对照，不跨批合并延迟。

**未按范式验收。** 在线revision未知，原件和失败响应保留；客户StaticKernel、低BS整数偏差、全78点均未完成。
