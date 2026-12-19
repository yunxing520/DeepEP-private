# 20261218_R10_dedicated_service_checkpoint

R10从R6-current隔离源生成独立角色变体；原headers和trace锚点保持。20个AIC和对应40个AIV持续计算/双K128展开，剩余16个AIV独立推进15peer dispatch、gather、SwiGLU及return。Matmul任务mod/stride改20，Input/Act等待改16；capacity*88和28 WorkerFlag物理布局保留，入口只一次SyncAll。服务组不分配HalfWeightProducer UB、不执行权重任务，两个计算AIV按原LiquidGmm本地empty协议drain。代码核对撤销初稿将AIV drain加PeerFlag编码的假设，bit4在Cube侧选择peer。两个shape实际C++任务/sequence与20核oracle一致，16角色各行单写，1→448→1和变路由flags边界/消费者单写通过。9项新测试及32项既有回归通过，四完整shape bisheng编译通过。初始运行生成器漏import re在执行前静态检查修正；本轮尚未执行NPU Golden或性能，不能声称阶段重叠或收益。

41项相关CPU检查、4个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：R9测量结束后隔离两case BS1→448→1 Golden；严格冷缓存两load BS1/448 ABBA/BAAB逐rank/replay和真实span；20/28计算资源代价与并行收益实测；在线revision/StaticKernel特定API包/BS1 P99/78点。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，原始在线读取输出随本轮保留。
