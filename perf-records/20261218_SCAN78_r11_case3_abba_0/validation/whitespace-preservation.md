# 原始字节保留

完整 `git diff --cached --check` 指出了从已冻结候选复制的 candidate.patch 第54/80/97行以及用户标准快照第62/120/122/123/174行的原有行尾空格/空行。本轮不修改这些证据。标准SHA保持04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。

日志、stderr、CSV、JSON和patch通过本目录 .gitattributes 禁止Git换行转换。Git进一步将原始SSH日志前三行的CR识别为行尾空白；保留CR，不参与代码行尾检查。diff --check排除原始日志、上述patch和标准快照，对其余文件检查；此处理只用于证据存档，不绕过Git hook，也不调整性能结论。
