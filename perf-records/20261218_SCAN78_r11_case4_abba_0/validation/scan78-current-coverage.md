# 冻结候选全扫描覆盖

|候选|case|方向|均衡和P99都完整的BS|
|---|---|---|---|
|r11|case3|abba|[1, 2, 3, 4, 5, 6, 7, 8]|
|r11|case3|baab|[]|
|r11|case4|abba|[1, 2, 3, 4, 5, 6, 7, 8]|
|r11|case4|baab|[]|

{'r11': (32, 624)}

**未按范式验收。** 只有 evidence_complete=true 的已完成manifest计数；两负载、两case、两方向共624 point/order。候选间不混合计数。
