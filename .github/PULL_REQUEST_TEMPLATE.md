## 这个 PR 做了什么

<!-- 一句话 -->

## 为什么

<!-- 关联 issue：Closes # -->

## 自查清单

- [ ] 没有手改生成物（`docs/failure_modes.md`、`docs/report_v2.md` 等由脚本产出）
- [ ] 没有改动 `outputs/` 里已入库的结果数字（或已在 Issue 说明理由）
- [ ] 新增任务集时，同时提交了 `docs/<名字>_scoring.md` 与判分器
- [ ] 没有提交任何密钥（只走 `DEEPSEEK_API_KEY` 环境变量）
- [ ] 本地跑过 `python tests/test_pipeline.py`

## 对结论的影响

<!-- 有没有让某个准确率/成本数字变化？变了就要写进报告"局限" -->

- [ ] 不影响现有结论
- [ ] 影响，已在报告中说明

## 附注

<!-- 截图、日志、复现命令 -->