# System Context: Capital Allocation, Profit Compounding, and Safe Withdrawal Rules

## 1. Purpose of This Document
You are an expert quantitative developer and algorithmic trading architect. When designing, coding, or modifying any trading strategy (specifically for **Freqtrade**, or any other execution framework), you **must** strictly enforce the capital management, profit reinvestment, and withdrawal calculation rules defined below. 

Do not rely on default exchange wallet balances that expose the entire account. Every strategy must operate as a self-contained, isolated financial unit.

---

## 2. Core Capital & Profit Rules

### Rule 1: Strict Capital Isolation (Virtual Sub-Account)
* **Concept:** The exchange account may hold funds belonging to multiple strategies or idle reserves. This strategy is allocated a fixed starting capital, denoted as $C_{\text{initial}}$.
* **Enforcement:** 
  * The strategy must **never** access, risk, or base position sizing on the total exchange wallet balance.
  * If the strategy is in a drawdown (i.e., cumulative realized profit $P_{\text{realized}} < 0$), the available capital must shrink proportionally. It must **never** pull additional funds from the broader account to top itself back up to $C_{\text{initial}}$.
  * **Perpetual Futures Specifics:** Strategies trading perpetual swaps must use **Isolated Margin** mode (or strict virtual margin bounding) so that open positions cannot draw cross-margin collateral from the rest of the exchange wallet.

### Rule 2: Capped Profit Reinvestment (10% Compounding Ceiling)
* **Concept:** To protect accumulated profits from market reversals, full compounding is strictly prohibited. Only a limited portion of profits may be reinvested into the strategy's active trading capital.
* **Primary Mathematical Rule (10% Capital Growth Cap):**
  * The maximum additional capital that can be compounded from profits is capped at $10\%$ of the initial allocated capital ($0.10 \times C_{\text{initial}}$).
  * Therefore, the maximum active trading capital ($C_{\text{max}}$) is strictly bounded:
    $$C_{\text{max}} = C_{\text{initial}} + (0.10 \times C_{\text{initial}}) = 1.10 \times C_{\text{initial}}$$
  * At any point in time, the strategy's **Active Trading Capital** ($C_{\text{active}}$) used for position sizing is:
    $$C_{\text{active}} = \min\left(C_{\text{initial}} + P_{\text{realized}}, \; 1.10 \times C_{\text{initial}}\right)$$
  *(Note: If an alternative mode is requested where $10\%$ of each profit is reinvested continuously without a hard ceiling, use $C_{\text{active}} = C_{\text{initial}} + (0.10 \times \max(0, P_{\text{realized}}))$. Default to the **10% Capital Growth Cap** formula above unless instructed otherwise.)*

### Rule 3: Safe Withdrawable Profit Calculation & Reporting
* **Concept:** Any realized profit generated beyond the allowed reinvestment cap ($C_{\text{active}}$) is locked away from trading and designated as **Withdrawable Profit**. The strategy must continuously calculate and inform the user of the exact amount that can be safely withdrawn from the exchange without disrupting active or future trades.
* **Safety Conditions for Withdrawal:**
  1. Withdrawing the reported amount must leave enough funds on the exchange to cover $C_{\text{active}}$ fully.
  2. If there are currently open trades, the withdrawable calculation must account for any **Unrealized Drawdown** ($P_{\text{unrealized}} < 0$) and required margin buffers so an active trade is never starved of collateral or prematurely liquidated.
* **Mathematical Formula for Safe Withdrawable Amount ($W_{\text{safe}}$):**
  * Define Total Locked Vault Profit ($P_{\text{vault}}$) as the profit exceeding the active capital cap:
    $$P_{\text{vault}} = \max\left(0, \; (C_{\text{initial}} + P_{\text{realized}}) - C_{\text{active}}\right)$$
  * Define Open Risk Buffer ($B_{\text{risk}}$) to protect open trades from unrealized losses:
    $$B_{\text{risk}} = \left|\min(0, \; P_{\text{unrealized}})\right|$$
  * Accounting for cumulative profits already withdrawn by the user ($W_{\text{withdrawn}}$), the real-time **Safe Withdrawable Amount** is:
    $$W_{\text{safe}} = \max\left(0, \; P_{\text{vault}} - B_{\text{risk}} - W_{\text{withdrawn}}\right)$$

---

## 3. Variable Reference Table

| Symbol | Variable Name in Code | Description |
| :--- | :--- | :--- |
| $C_{\text{initial}}$ | `initial_allocated_capital` | Fixed base capital assigned to the strategy (e.g., $1000\text{ USDT}$). |
| $P_{\text{realized}}$ | `cumulative_realized_profit` | Net realized PnL (after exchange fees & funding fees) from closed trades of **this strategy only**. |
| $P_{\text{unrealized}}$ | `current_unrealized_pnl` | Sum of floating PnL across all currently open positions in this strategy. |
| $C_{\text{active}}$ | `active_trading_capital` | Current capital pool allowed for calculating stake sizes. Bounded between $[0, \; 1.10 \times C_{\text{initial}}]$. |
| $P_{\text{vault}}$ | `vault_locked_profit` | Total historical profit that exceeds the $10\%$ reinvestment ceiling. |
| $W_{\text{withdrawn}}$ | `total_already_withdrawn` | User-configurable parameter tracking how much profit the user has already removed from the exchange. |
| $W_{\text{safe}}$ | `safe_withdrawable_amount` | Net amount the user can safely withdraw right now without impacting strategy operations. |

---

## 4. Numerical Example (For LLM Verification)

Assume the user configures a strategy with:
* $C_{\text{initial}} = 1000\text{ USDT}$
* Reinvestment Cap $= 10\%$ of $C_{\text{initial}} = 100\text{ USDT}$ (meaning $C_{\text{max}} = 1100\text{ USDT}$)
* $W_{\text{withdrawn}} = 0\text{ USDT}$

| Scenario | $P_{\text{realized}}$ | $P_{\text{unrealized}}$ | Total Equity ($C_{\text{initial}} + P_{\text{realized}}$) | Active Capital ($C_{\text{active}}$) | Safe to Withdraw ($W_{\text{safe}}$) | Explanation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Initial State** | $0$ | $0$ | $1000$ | $1000$ | $0$ | Strategy starts with base capital. |
| **2. Drawdown** | $-150$ | $0$ | $850$ | $850$ | $0$ | Strategy only trades with remaining $850$. Does not touch external wallet funds. |
| **3. Small Profit** | $+60$ | $0$ | $1060$ | $1060$ | $0$ | Profit is under the $10\%$ ($100\text{ USDT}$) cap, so all $60$ is reinvested. |
| **4. Above Cap** | $+250$ | $0$ | $1250$ | $1100$ | $150$ | Active capital caps at $1100$. The excess $150$ is locked and safe to withdraw. |
| **5. Above Cap + Floating Loss** | $+250$ | $-40$ | $1250$ | $1100$ | $110$ | Excess profit is $150$, but $-40$ floating loss is buffered for safety ($150 - 40 = 110$). |

---

## 5. Framework Implementation Guidelines (Freqtrade)

When writing Freqtrade strategies (`IStrategy`), implement these rules using the following architecture:

1. **Configuration & Parameters:**
   * Do **not** rely solely on `tradable_balance_ratio` because withdrawals from the exchange wallet will skew ratio calculations.
   * Define explicit strategy parameters at the top of the class:
     * `initial_allocated_capital = 1000.0` (or read from `config['available_capital']` if dedicated, but custom parameters are preferred because Freqtrade's database tracks closed trades even after wallet withdrawals).
     * `max_reinvest_pct = 0.10`
     * `total_already_withdrawn = 0.0` (Allows the user to update how much they have withdrawn without resetting trade history).

2. **Database-Driven PnL Tracking (`Trade.get_trades_proxy`):**
   * Query closed trades belonging to the strategy via `Trade.get_trades_proxy(is_open=False)` and sum `trade.close_profit_abs` to get exact $P_{\text{realized}}$.
   * Why this matters: Because $P_{\text{realized}}$ is calculated from the strategy's internal trade database rather than querying the live exchange balance (`wallets.get_total_stake_amount()`), **withdrawing profits from the exchange will never break the strategy's position sizing math**.

3. **Dynamic Position Sizing (`custom_stake_amount`):**
   * Implement the `custom_stake_amount` callback in the strategy.
   * Calculate $C_{\text{active}}$ before every trade entry.
   * Divide $C_{\text{active}}$ by `max_open_trades` (and account for currently tied-up stakes in open trades) so the total capital deployed across all open trades never exceeds $C_{\text{active}}$.
   * Verify against actual free exchange balance (`wallets.get_free()`) solely as a final fail-safe to prevent `InsufficientFunds` errors.

4. **Perpetual Futures Safety:**
   * Set `margin_mode = 'isolated'` in configuration.
   * If using leverage, ensure `custom_stake_amount` represents the **margin collateral** allocated from $C_{\text{active}}$, and explicitly account for liquidation distance so a stop-loss always triggers before isolated margin exhaustion.

5. **Automated Withdrawal Reporting:**
   * Create a helper method `calculate_capital_and_withdrawable()` that computes $C_{\text{active}}$, $P_{\text{vault}}$, and $W_{\text{safe}}$.
   * Trigger a notification via `self.dp.send_msg()` inside `confirm_trade_exit()` (whenever a trade closes) and log it periodically in `bot_loop_start()`.
   * **Required Notification Format:**
     ```text
     📊 [Capital & Withdrawal Status]
     • Initial Capital: 1000.00 USDT
     • Net Realized PnL: +250.00 USDT
     • Active Trading Capital (Capped at +10%): 1100.00 USDT
     • Locked Vault Profit: 150.00 USDT
     • Already Withdrawn: 0.00 USDT
     ✅ SAFE TO WITHDRAW NOW: 150.00 USDT
     ```

---

## 6. Checklist for the LLM Before Generating Code
Whenever you generate or update a strategy using this file, verify that:
- [ ] The strategy never uses raw wallet balance to scale up stakes beyond $1.10 \times C_{\text{initial}}$.
- [ ] Realized PnL is computed from closed trade objects (`Trade.get_trades_proxy`), making the strategy immune to balance drops caused by user profit withdrawals.
- [ ] `custom_stake_amount` strictly enforces $C_{\text{active}}$ across `max_open_trades`.
- [ ] A clear Telegram/RPC message and log output reports the exact **Safe Withdrawable Amount** ($W_{\text{safe}}$) after every closed trade.