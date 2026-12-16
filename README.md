# 贝瑞基因（000710）· V9.2 仓位研究与 D3V 每日信号

**2026-12-16 检查发现每日信号已过期。** [运行日志](data/daily_signal.log)显示 AKShare 接口更名后，个股、上证、深成指和创业板指更新失败，沿用了旧数据。[最近信号](data/last_signal.json) 的 `as_of` 停在 2026-11-13。工作流成功或日志显示 7/7 均不能证明行情已更新。使用前请核对交易日期。

## V9.2 仓位研究

主线已包含 [V9.2 回测入口](code/position_management_experiment.py)。[每日工作流](.github/workflows/daily.yml) 仍运行 [D3V](code/daily_signal.py)，收盘后生成信号，未接入 V9.2。

- 上证 MA25、基因测序 MA50 均使用上一交易日数据。个股使用截至 14:55 的五分钟线，结合 MA5、MA20 和 ATR 调整目标仓位。
- 上涨减仓触发后，基础减仓幅度为 42.5 个百分点。量比超过 2 时，减仓幅度为 `max(0.30, 0.425 × √(2 / 量比))`，最多减至空仓。
- 默认窗口实际覆盖 2022-01-04 至 2026-12-14，共 1198 个交易日。原脚本累计收益 +392.79%，最大回撤 -3.45%，2026 年 +22.80%，调仓 89 次。2026 年已参与多轮比较，独立验证价值有限。

**成交与时序限制**　原脚本按 14:55 信号价同时成交，未计入下单延迟。复权比例引用当日收盘数据，本次样本比例均为 1，盘中部署前须改用当时可得的复权因子。20 天分钟线末价与日线收盘价不一致。历史表现不代表未来。

### 复现默认回测

安装 requirements.txt 中的依赖。行情接口读取 `~/Library/Application Support/hithink-finance/credentials.env` 中的 `HITHINK_FINANCE_API_KEY`。另需准备贝瑞基因前复权五分钟 CSV，覆盖 2021 年初至窗口末日，包含 date、time、open、high、low、close、volume、amount，time 示例为 `20260105145500000`。凭据和分钟缓存均不随仓库分发。

```bash
python3 code/position_management_experiment.py \
  --minute-cache /tmp/brjy_5m_qfq_2020.csv \
  --out "$(mktemp -d)/v92.json"
```

查看输出 JSON 的 `selected_candidate`、`latest.selected_position_pct` 和 `latest.selected_risk_cap_pct`。后两项分别为窗口末日目标仓位和上限。脚本固定校验默认窗口的 V6 基线，更换日期可能触发校验失败。

> ⚠️ 本项目仅供技术研究与学习，**不构成任何投资建议**；策略历史表现不代表未来收益，实盘前请自行评估风险。

## 目录结构

```
.
├── code/                         # 全部 Python 代码
│   ├── daily_signal.py           # 每日信号主脚本：增量更新 7 标的数据 + 计算 D3V 信号
│   ├── download_data.py          # 全量历史日线下载（东财优先，新浪回退，前复权）
│   ├── analyze.py                # 技术指标分析：MA/RSI/MACD/ATR/量能/VWAP 等
│   ├── backtest.py               # 单策略回测（信号当日收盘计算、次日生效）
│   ├── optimize.py               # 参数网格优化 + 样本外/扰动/压力校验
│   ├── deflated_sharpe.py        # DSR/PSR/MinTRL 统计检验（多重试验校正）
│   ├── walk_forward.py           # 滚动walk-forward(逐年重训+样本外+聚合DSR)
│   └── intraday_backtest.py      # 盘中14:30/14:45实时决策试点(baostock 5分钟线)
├── docs/
│   └── methodology.md            # 方法论评审与统计检验报告（含归一化口径修正说明）
├── data/                         # 历史数据与信号输出（脚本自动维护）
│   ├── sz000710_daily_qfq.csv    # 贝瑞基因前复权日线（含换手率）
│   ├── sh512010_daily.csv        # 医药 ETF（板块门控）
│   ├── sh512170_daily.csv        # 医疗 ETF
│   ├── sz399006_daily.csv        # 创业板指
│   ├── ths_gene_sequencing_daily.csv  # 基因测序板块指数(同花顺, 2015起, 第二门控备选)
│   ├── sz399001_daily.csv        # 深证成指
│   ├── sh000001_daily.csv        # 上证指数
│   ├── last_signal.json          # 最新信号（含各门控明细）
│   ├── signal_log.csv            # 历史信号流水
│   ├── experiments_log.csv       # 试验登记簿（每次网格/变体/审计一行）
│   ├── optimized_params.json     # 当前策略参数
│   └── daily_signal.log          # 运行日志
├── .github/workflows/daily.yml   # GitHub Actions：工作日 17:30（北京时间）自动执行
├── requirements.txt
├── run_daily.sh                  # 本地一键：更新数据 → 算信号 → 提交推送
└── README.md
```

## 策略规则（D3V，2026-08-06 重训定稿）

| 项目 | 规则 |
| --- | --- |
| 进场条件 | close>MA3 且 MA3>MA20 且 RSI<80 且 +DI>-DI 且 医药ETF>MA20 且 创业板>MA30 且 换手率 0.8%~10% |
| 仓位 | min(40% / 20 日年化波动率, 100%)，百分比仓位 |
| 成交假设 | 信号次日开盘成交；大跳空 ≥3% 等回撤（高开不追、低开不杀） |
| 出场 | 任一进场条件失效，次日开盘卖出 |
| 时间因果 | 指标只用当日及以前数据；持仓信号 shift(1) 次日生效，无未来函数 |

## 当前信号与仓位

> 快照截至 **2026-08-31 收盘**；每日 17:30 由 GitHub Actions 自动更新 `data/last_signal.json`（完整门控与指标明细），README 内快照随维护提交刷新。历史信号流水见 `data/signal_log.csv`。

| 项目 | 值 |
| --- | --- |
| 信号日期 | 2026-08-31 |
| 最新收盘 | 8.92 |
| 当前仓位（今日应持仓） | 0% |
| 明日目标仓位 | 0% |
| 动作 | 空仓等待 |
| 门控明细 | close>MA3 ❌、MA3>MA20 ❌、RSI<80 ✅、+DI>-DI ✅、医药ETF>MA20 ❌、创业板>MA30 ❌、换手率0.8%~10% ✅ |

数据完整性：贝瑞基因/医药ETF/医疗ETF已更新至 2026-08-31 收盘；上证/深成/创业板当日东财源被代理拦截，新浪源滞后至 08-28，门控按保守缺失关闭（创业板门控本就不满足）。8/31 信号为空仓：个股收盘跌破 MA3 且 MA3 下穿 MA20、医药ETF 跌破 MA20、创业板低于 MA30（数据缺失亦保守关闭），换手 5.73% 在区间内。

### 调仓执行规则

| 动作 | 含义 | 执行 |
| --- | --- | --- |
| 买入/加仓至目标仓位 | 明日信号满足进场条件 | 次日开盘买入「目标仓位 − 当前仓位」差额 |
| 持有 | 信号延续 | 不操作 |
| 卖出/清仓 | 任一进场条件失效 | 次日开盘卖出全部持仓 |
| 空仓等待 | 进场条件未满足 | 不操作 |

- 成交约定：次日开盘成交；大跳空 ≥3% 时等回撤——高开 ≥3% 不追买，等价格回落至昨收价成交；低开 ≥3% 不杀跌，等反弹至昨收价成交；当日未成交则顺延。
- 仓位计算：目标仓位 = 信号 × min(40% / 20 日年化波动率, 100%)，永不满仓超配，每次只补目标与当前之差。
- 数据缺日：某标的缺最新交易日数据时，该门控强制关闭（保守处理）。

### 历史回测（retrace 口径：次日开盘+大跳空≥3%等回撤，成本 0.1%/边即往返0.2%，可复现）

收益按**连续运行口径**统计：指标用全历史数据预热（与实盘一致），从窗口起点按净值增长率 `(1+eq)/(1+eq₀)-1` 归一化（2026-08-07 修复了此前用裸净值相除导致的夸大）。

| 区间 | 策略收益 | 最大回撤 | Calmar | 买入持有 |
| --- | --- | --- | --- | --- |
| 2017+ | +529.5% | -14.3% | 1.55 | -82.9% |
| 2021+ | +269.1% | -8.9% | 3.10 | — |
| 2013+ | +820% | -14.3% | 1.44 | — |

冷启动口径交叉校验（窗口内从零重算指标，无历史预热）：2017+ +529.5%/-14.3%、2021+ +269.1%/-8.9%、2013+ +820.0%/-14.3%，与连续运行口径一致（窗口起点空仓、预热期无信号）。

> **统计显著性披露（DSR）**：经 594 点参数网格的多重试验校正，策略 PSR vs 0 ≈ 1.0（正收益几乎确定），但 DSR 均低于 0.95（2013+ 0.94、2017+ 0.62、2021+ 0.51）——"跑赢参数搜索运气"不显著，回测收益应视为乐观上界。方法与完整分析见 [docs/methodology.md](docs/methodology.md)。
>
> 参数经 2015–2018 样本内选择、2019 后样本外验证并做邻域扰动检查；回测未考虑涨跌停无法成交、停牌、T+1、滑点等现实约束；历史表现不代表未来。

### 方法论改进试行结果（2026-08-07，详见 [docs/methodology.md](docs/methodology.md)）

- **滚动 walk-forward 已试，不采用**：10 折×594 点逐年重训，聚合 +50.7%/Calmar 0.30，远劣于固定 D3V 同窗口 +523.3%/Calmar 1.46（IS 按 Calmar 选参偏向保守低仓，OOS 几乎不交易）→ 维持参数先验固定；
- **成交约束已补**：`--limit-block` 强制一字板不可成交（一字涨停只拦买入、一字跌停只拦卖出），验证与 retrace3% 默认结果完全一致（+529.5%/-14.3%）；停牌日数据源直接省略、T+1 无同日往返天然满足；
- **试验登记簿已建**：`data/experiments_log.csv` 记录全部历史尝试与新试验，DSR 的 n_trials 可追溯。
- **板块关联门控已试，维持创业板**（SECTOR-001，详见 [docs/methodology.md](docs/methodology.md) §7）：贝瑞基因与基因测序板块日收益相关性最强（0.62，2024+ 0.68；创业板仅 0.45/0.32），但基因测序门控回测 +375.4%/-16.7% 劣于创业板 +529.5%/-14.3%——板块指数含个股自身属冗余信息，创业板是正交的市场风险过滤器；基因测序数据与代码已入库，`daily_signal.py` 中 `SECOND_GATE` 一行可切换（默认 `cyb`）。

### 盘中实时决策试点（2026-08-07，详见 [docs/methodology.md](docs/methodology.md) §6）

用 baostock 5 分钟线在 T 日 14:30/14:45 实时计算 D3V 信号并当场买卖（板块门控用 T-1 值）。窗口 2020+ 结果：收益不如次日 retrace（+332% vs +430%），但回撤从 -14.3% 降至 -10.2%、Calmar 2.53 略高——属于"用收益换回撤"的权衡，**未切换为正式执行口径**。另测了无时钟的**规则触发**模式（信号变即成交/T+1 约束）：+210.8%/-23.3%，全面劣于固定时点——盘中早期信号噪音大，T+1 使假信号隔夜扛单；纯规则确认（连续 24 bar）也仅 +239%/Calmar 1.38，仍不采用。**纯价格触发规则**（突破昨高/开盘30分钟区间/VWAP/MA5/昨收±2%等，触发即买卖、不看收盘价，12 组全测）最优也仅 pct2+门控 +249.8%/-25.5%/Calmar 0.86，且不带 D3V 门控的均线类规则接近亏光（-97.5%）——价格触发只提供时机、方向仍靠 D3V 门控，**全部劣于日线 retrace 基线**，维持日线口径。

## 快速开始

```bash
pip install -r requirements.txt

# 每日信号（增量更新数据并计算）
python3 code/daily_signal.py

# 只重算信号，不更新数据
python3 code/daily_signal.py --no-update

# 本地一键：更新数据 + 算信号 + 提交推送 GitHub
./run_daily.sh
```

## 复现回测

```bash
python3 code/optimize.py data/sz000710_daily_qfq.csv \
  --fasts 3 --slows 20 --rsi-ceiling 80 --stops none --vol-target 0.4 \
  --adx 0 --sector-csv data/sh512010_daily.csv --sector-ma 20 \
  --extra-csv data/sz399006_daily.csv --extra-ma 30 --trend di \
  --turnover-range 0.008,0.10 --execution retrace --retrace-gap 0.03 \
  --cost 0.001 --split 2017-01-01        # 追加 --limit-block 启用一字板阻断

# 滚动 walk-forward（10折×594点，含聚合DSR）
python3 code/walk_forward.py data/sz000710_daily_qfq.csv \
  --sector-csv data/sh512010_daily.csv --extra-csv data/sz399006_daily.csv

# 盘中实时决策试点（需 baostock；分钟线自2020-01-02起）
python3 code/intraday_backtest.py --decision 1430      # 固定时点 14:30（或 1445）
python3 code/intraday_backtest.py --trigger rule        # 规则触发（无时钟，默认即时）
python3 code/intraday_backtest.py --trigger rule --confirm 24   # 规则+连续24根bar确认
python3 code/intraday_backtest.py --trigger price --price-rule pct2  # 纯价格触发(6规则×门控开关, 试点)
```

## 数据说明

- 个股：东财 `stock_zh_a_hist` 优先，失败回退新浪 `stock_zh_a_daily`，前复权，含换手率
- 指数：`index_zh_a_hist` / `stock_zh_index_daily`
- ETF：仅东财 `fund_etf_hist_em`（`adjust="qfq"` 前复权）；新浪 `fund_etf_hist_sina` 为不复权口径，与 qfq 历史不兼容，**禁止回退换源**（曾因此静默重写 ETF 历史、翻转板块门控，2026-08-07 已修复并回滚）
- 更新策略：增量拉取近 15 日及当天，按日期去重合并，避免覆盖历史

## 自动更新

- GitHub Actions：工作日 UTC 09:30（北京时间 17:30）自动运行，提交 `data/` 与 `code/` 变更
- 本地定时（可选）：`crontab -e` 添加 `35 15 * * 1-5 cd /path/to/repo && ./run_daily.sh`

## 免责声明

本项目仅供技术研究，不构成投资建议；策略历史表现不代表未来收益，实盘前请自行评估风险。
