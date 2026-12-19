# R21 core17 同场control A5失败

原轮只有3/16点、256profiler、1920span/prepare、75保留A5和96零误差Golden，35审计缺项已备份。case4 ABBA、BS448 P99最后A臂（原cached17/11控制）16rank记录相同错误。全部rank完成，但进入公共SleepClock已经晚于reference 689194.491～696299.571µs，校正后release skew 7105.080µs。原guard正确拒绝，失败组不算收益，3个完整点微小改善不足通用结论。

本轮NPU测量期间没有远端bisheng编译。仅有原始时钟样本，不足以定位host延迟或资源抖动原因；不把此前并发编译相关性当作根因。原保护保留、不自动重复已完成点，R21剩余13点待测，生产默认不替换。**未按范式验收。**
