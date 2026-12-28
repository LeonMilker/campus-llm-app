#任务三离线降级检查

-通过:2/2
-口径:结果里要写清实际用的backend;API失败降级到mock时fallback_used=True,不能把mock结果记成真实模型结果。

-通过:直接使用mock|label=ad,backend=mock,fallback_used=False
-通过:API连不上,降级到mock|label=ad,backend=mock,fallback_used=True
