# R5：AIV1 半 K128 与非阻塞 credit

R3 的 AIV0 展开完整 K256，MIX compute span 远长于串行基线，两 AIV 各展开 K128 的原始 `gmm::Produce/Consume` 需要恢复到流水内。单纯在 AIV1 cooperative 热循环调用阻塞 Produce 会卡在 L1 empty，并阻止其完成 Cube 所等的 InputFlag/ActFlag；必须先保证依赖、再提交半 tile。

候选方案：

1. 将每核共同的 fragment/phase/Ntile/Kgroup 序列抽为 CPU 可检查的 cursor，与 AIV0/AIC 的四 fragment 交错序列完全相同，包括空专家和末批。
2. AIV0 只展开 K128 plane0；AIV1 只展开 plane1，使用现有 ExpandK128，不改变 nibble/meta、INT32 全 K 累加和 BF16 投影精度。
3. AIC 原 Consume 的双 PeerFlag 等待保留；每次消费后返回每个 producer 的 empty event。AIV1 不能盲等硬件 empty，Cube 在已完成 MTE1、已归还 slot 后发布 GM generation credit；cooperative 只在本次 credit 足够时提交。
4. AIV1 每次最多一个 K128 tile，先推进 send/gather/activation/return，再查看 credit 和当前 task 所需全部 InputFlag/ActFlag；发现依赖未齐立即转下一 cooperative 轮，不占住发送者。
5. 半 producer 双 bank 共 99328B，Projector case4 共106560B，8row gather32800B，合计238688B<248KiB。用同一 TPipe 先预留 producer arena 和手工事件，再初始化 gather/Projector队列；raw0地址不再与 TQue重叠。
6. credit 位于 scratch worker-done 后新尾区，由 AIC 单写，新增初始化与 final drain。每 replay 清旗标；sequence/capacity 只在同 invocation有效，检查生成全 shape 与 runtime 分配一致。

验证：先 CPU 序列/credit红测；四套 fixed shape；两case Golden1/448/1含mask、prequant、图内路由变化；冷cache ABBA/BAAB8replay 两load两BS，与基线和 R4 同口径对照；如果收益不足仍提交原始失败证据。独立trace应区分 dispatch WQE提交、实际128展开、credit等待，不把等待包进展开。

必须先查 A5 API 是否存在非阻塞 intra-event 查询。若可直接查 empty event，优先用硬件查询消除 GM credit 发布；未观察真实 API前不猜函数名。

已核对当前CANN9.2.T101 x86_64-linux/asc/include/c_api/sync/sync.h及impl/c_api/reg_base_impl/sync_intf_impl.h。公开接口只有asc_sync_intra_arrive/asc_sync_intra_wait，3510实现调用set_intra_block/wait_intra_block，未见公开的nonblocking query/test。声明SHA256为60a6eef5e2ec881cfeed13b8f0ae2620e1d79e0e4961cc95e32bc1d5c33fa626，实现SHA256为d50e098a46fd8a7f256b43ca057522491cbb97c966b0b9f554f1786409728f15。原始证据r5-sync-implementation.log。

可以简化credit为每核一个已消费Kgroup累计值而非每slot一个flag：每当Cube消费第s个Kgroup的两个K128平面、MTE1完全读出并归还两producer的硬件empty事件后，发布completed=s+1；AIV1只在sequence<3或completed>=sequence-2时提交。首3个slot已初始化空；后续每次应只对应唯一generation。AIV1还需非阻塞检查当前task所有InputFlag(phase0)或ActFlag(phase1)，防止Cube在以前task的激活依赖上停住。计算producer cursor应独立推进，不能依赖ProjectStep后发生的activation cursor。

GM credit发布前用独立MTE1_S事件保证L1读取完成及empty事件提交；事件与硬件PeerFlag命名空间分离。原始gmm::Consume归还producer0后可以和producer0重用前半L1并行，但credit必须在两个part都读完之后，确保合作producer1不覆盖尚未读出的平面。末尾合作AIV1只drain自己的V_MTE2/MTE3_V和producer1 empty事件，再做worker完成；AIV0只drain producer0；Cube不消耗多余empty事件。

实施参考：

- 给fragment::MatmulBatch增加默认false的halfProducer模板参数；默认路径完全不变。half路径AIV0使用gmm::Produce（get_subblockid为0），Cube使用gmm::Consume并在MTE1_S(3)完成后发布CreditFlag；credit地址为(capacity*88+cores+block)*flagStride，scratch长度(capacity*88+56)*32。Credit是Cube单写，入口cooperative清尾区后SyncAll，再初始化Cube两套PeerFlag empty。
- AIV1新增HalfProducer，99328B TBuf先于gather/Projector申请，使用TBuf实际UB地址替代gmm::Produce的raw0。必须在Projector初始化前从同TPipe预留V_MTE2、MTE2_V、MTE3_V、V_MTE3各2个event，防止与自动TQue重用0/1。gather继续预留MTE2_MTE3，Projector精度不改。
- AIV1独立权重TaskCursor产生与现AIC/AIV0完全相同的4fragment lookahead order，各phase独立base offset，而Kgroup sequence跨phase连续。Peek给出phase/f/col/g/sequence；空核任务跳过但更新base。每轮send→gather→activation→return→可选halfProducerStep，按信用和当前fragment全部ready逐项非阻塞检查。
- 新开关half producer默认false，编译缓存身份、with_static_shape和bench候选标签传播。trace先拒绝half组合，正常profile真实span不受限。full shape的_freeze仍保留旧锚点；若改变命名则新增生成分支并用独立CPU合同测试先红后绿。

补充约束：A5公开C API的AIC MTE1通知没有到S的分支，MTE1_S不能凭空使用。若采用GM credit，必须确认AscendC是否支持该事件；否则用独立MTE1_MTE2(3)→MTE2_S(3)桥接保证发布，注意额外每Kgroup同步可能消耗收益。

更轻的首版可不引入GM credit：AIV1在每个新(fragment,phase)开始前非阻塞检查全部InputFlag/ActFlag，通过后仅提交一个gmm::Produce式K128 quantum，随后回到sender/gather/projector；每个以前producer1 quantum都曾经过同样ready检查，故L1空slot等待只依赖已经发布的半tile和已就绪的本地Cube任务，不能形成“自己未生产的激活/输入”循环。首次3个slot已空，等待至多本地olderKgroup；这仍需实际trace验证等待气泡，不能宣称完全非阻塞硬件提交。缓存已检查的fragment+phase，避免每Kgroup重复28个GM读。若此方案的有限等待导致peer发送延迟，再单列GM credit版对照。两方案不能同时改metadata以免归因不清。
