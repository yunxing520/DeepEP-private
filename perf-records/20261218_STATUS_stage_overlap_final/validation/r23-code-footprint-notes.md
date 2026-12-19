# R23 冻结二进制的代码体积诊断

只读检查12份已冻结库，不编译、不调用NPU API、不产生性能数字。所有库的实际SHA-256与R23 checkpoint逐一一致。

宿主共享库是ELF machine 62；其`__aicore_rel_binary`与`.aicore_binary`分别含有machine 4137的device ELF。不能用宿主`.text`当作Ascend指令体积。

|静态shape（H,I,E,BS）|R22 `.aicore_binary` device `.text` bytes|R23 bytes|
|---|---:|---:|
|3840,1280,24,1|74288|74288|
|3840,1280,24,448|70696|70696|
|4096,1536,40,1|75568|75568|
|4096,1536,40,448|70696|70696|

相应rel device可执行段增加48、56、56、144 bytes；rel与最终段是不同表示，不能相加。这些是整份device ELF的代码体积，包含多个算子，不能当作单个LiquidFragment的工作集，更不能据此认定ICache命中、未命中、利用率或性能根因。动态shape为None的辅助库未参与上述静态shape对照。

完整section offset、size、machine、每个嵌入ELF、外层/嵌入段SHA及编译flags见`r23-code-footprint.json`；复核脚本与原始输出一并保存。本诊断未按范式验收，最终性能结论以同场逐rank/replay原始记录为准。
