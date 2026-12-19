# R22 主机准备未来时间余量

R19/R21实际16rank A5保护失败都发生在主机准备耗时超过原200ms余量，全部rank完成也不能计为有效。新基准添加显式--clock-lead-us，默认仍200000；R22之后两臂统一1500000。校准、同stream L2/inputs/64KiB NOP/SleepClock/算子、entered+offset<reference<=released+offset及completed>released保护逐字节不变，原clock SHA记录；算子真跨度及release→completion均不包含这段等待。不是放宽迟到guard，也不把旧失败改为有效。

3 RED→19测试GREEN，非法范围在torch前拒绝、完整候选回归、余量写入environment。只新增benchmark配置和启动参数，所有已有kernel headers/binary不变，上传独立r22-source脚本不进行远端编译。两个同场性能pair需要另行测量并逐replay证明未迟到；此准备记录**未按范式验收**，尚无性能数字。
