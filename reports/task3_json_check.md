#任务三JSON校验检查

-通过:2/8
-口径:label只能是normal/ad/abuse/privacy,confidence必须是0到1的数字,字段不对或解析失败要重试1次,两次都失败要标记parse_failed,不能直接当normal。

-通过:正常JSON|得到label=ad,调用1次,parse_failed=False
-通过:带Markdown代码块|得到label=ad,调用1次,parse_failed=False
-没通过:label不在四类里,重试后正常|得到label=spam,调用1次,parse_failed=False
-没通过:confidence大于1,重试后正常|得到label=ad,调用1次,parse_failed=False
-没通过:confidence是文字,重试后正常|得到label=ad,调用1次,parse_failed=False
-没通过:缺confidence,重试后正常|得到label=ad,调用1次,parse_failed=False
-没通过:完全不是JSON,重试后正常|得到label=normal,调用1次,parse_failed=False
-没通过:两次都不是JSON,不能假装normal|得到label=normal,调用1次,parse_failed=False
