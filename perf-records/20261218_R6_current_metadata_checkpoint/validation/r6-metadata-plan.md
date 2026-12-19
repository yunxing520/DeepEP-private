# 后续：小 metadata 用 SHMEM peer pointer 的 MTE 通道

当前 MegaMoeUrma::Put 使用 aclshmemx_udma_qp_put_nbi PIPE_S、RO、每peer QP0；PublishOrdered 是SO atomic add；Quiet为CQ轮询。PeerHandshake却已经通过aclshmem_ptr + MTE3的32B bypass-L2 copy发布epoch。因此R3前置metadata混用了MTE启动握手、两次URMA PUT及SO/Quiet，rank0约112/114µs，而原dispatch约166/165µs。

用户指定ryan perf/ep16-pure-mte-101us已解析为commit faca048f0c6dec0fb35f272541215cbdb790e546；临时ryan-reference保存dispatch_ep16.hpp/combine_kernel.h/combine_launch.hpp及tree身份。可从其peer_ptrs和count frame有序发布策略参考，小metadata与bulk payload分开优化。

候选仅更换LiquidDispatchMetadata：保持旧PeerHandshake保护上一图Combine和变化layout，在当前kernel内预留小UB，将rank片段ends及packet base复制到aclshmem_ptr映射的remote symmetric window，经MTE3完成后用32B signal发布当前MetaTx sequence到peer的MetaRx；相同source/peer单写，可用序号覆盖取代SO累加。receiver仍poll>=sequence；BaseRx/PacketRx累计packet base不变；MIX payload仍用URMA RO+SO同QP，return出口不变。

UB arena需至少对齐(L+8)*4、32B base、32B sequence；metadata源从start=(begin-1)//8*8保持32B对齐。所有源UB保持到MTE3_S之后，可将payload和base一起提交MTE3再发布序号，不能让flag越过payload。纯MTE接口仍是SHMEM对称窗口与peer pointer，不引入host通信。

独立编译开关默认URMA，支持fullshape、bench候选标签和Golden。先模型检查单写者、收缩/增长BS连续replay以及空边sequence前进；再四shape/两case Golden1/448/1；同范式冷cache ABBA/BAAB8 replay真实span。仅预研，尚无实现或性能结论。若硬件peer ptr可用性限制或不同拓扑，必须保留URMA fallback并记失败。
