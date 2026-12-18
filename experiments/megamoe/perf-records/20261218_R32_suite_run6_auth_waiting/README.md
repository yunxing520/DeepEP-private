# GPT 性能与打点等待记录

更新时间：2026-12-18T19:40:12.306907+08:00
最后可确认的设备观测：2026-12-18T19:37:06.671597+08:00
最后确认时性能完整用例0/8、打点场景0/4；当前远端状态因认证过期无法查询。
原等待进程未被主动终止或重启，仍使用既定同一次设备锁和20:00窗口。
SSH/Kerberos凭据过期，自动续期失败；需恢复ubx1登录后确认进程并回收数据。
本次请求包含8个性能用例和4个case3打点场景，均未取得完整测量证据，**未按范式验收**。
共享卡占用任务来自宿主机tiger账号，通过agent_test容器执行gate2脚本；无法确定具体人员或Agent会话。
外部脚本固定266用例，每段启动16进程，用例间没有主动让卡等待；查询时最新日志启动第158个用例。
[启动来源与调度证据](validation/external-launch-origin.json) · [原始设备观测](validation/suite-run6-observations.jsonl) · [认证失败记录](status.json)
[固定测试脚本](../../docs/gpt-acceptance-suite.md) · [GitHub备份分支](https://github.com/yunxing520/DeepEP/tree/backup/gpt-suite-r32-20261218-1848)
此前中断数据保留原始证据，不填充本轮未完成项。
