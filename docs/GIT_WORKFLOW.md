# Git 托管与工作流

目标仓库：<https://github.com/hanyilinn/MTB-EEG>。

2026-11-01 检查时，仓库为 **public**，`main` 已有一条 README 初始提交 `8600de643917bdaae79c5329bf4fbf4874e9f02a`。当前 GitHub 连接对该仓库具有读写权限。原工作区最初只有空 `.git`，没有提交或远程。

本次保留远程原始历史，准备本地分支 `codex/project-audit-20261101`，将 `origin` 配为上述仓库，并沿用远程已有作者 `Yilin Han <105486492+hanyilinn@users.noreply.github.com>`。仅设置本仓库配置。

## 连接能力

GitHub 连接器已经可以读取仓库和执行其支持的写操作，无需把密码、令牌或 SSH 私钥发送到聊天。本机尚无 GitHub CLI，原生 HTTPS Git 请求先遇到受限代理、授权环境中的重试又连接重置。原始 README、树和签名提交通过已授权 GitHub 连接读取，逐对象 SHA-1 完全一致后导入本地，未重写远程历史。

连接器授权与终端 Git 网络/凭据是两件事。当前可以通过连接器管理仓库；终端 `git fetch/push` 仍需可达 GitHub 的网络和 Git Credential Manager 登录状态。不要把实验服务器的 SSH 密钥当作 GitHub 凭据。

## 提交范围

`.gitignore` 只开放源码、部分协议配置与文档。以下内容留在本地：论文、统计结果、原始数据、模型权重、审计原始记录、PNG/PDF、软件环境、绘图技能仓库和临时文件。首次提交前用 `tools/prepare_git_inventory.py` 检查候选清单和疑似密钥；已跟踪文件不受后续 `.gitignore` 自动保护，所以发布前仍需检查 `git diff --cached`。

```bash
git status --short
git diff --cached --stat
git log --oneline --decorate -5
```

本次只准备和保存本地审阅分支；是否发布到当前公开仓库，需在看到代码清单与第三方来源记录后由作者决定。此前“不上传论文或实验数据”的约束继续适用。选择私有仓库时，可由仓库所有者在 GitHub Settings → General → Danger Zone → Change repository visibility 调整。

## 日常工作

一个实验改动一个分支；运行前提交配置与代码，记录 commit；结果清单另存哈希、数据版本和输出目录。修改汇总解释、修复代码和新增实验分别提交。正式冻结后打 tag，并以 PR 审阅后合并；禁止通过强制推送覆盖原有历史。
