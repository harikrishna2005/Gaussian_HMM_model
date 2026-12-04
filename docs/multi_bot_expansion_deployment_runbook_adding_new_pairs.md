# Multi-Bot Deployment Guide: Adding New Currency Pairs (`BTC/USDT`, `ETH/USDT`, etc.)

Use this guide whenever you deploy a second, third, or fourth trading bot (such as `BTC/USDT` or `ETH/USDT`) onto your existing **Oracle Cloud VM (`140.245.200.159`)** and connect it to your **Raspberry Pi FreqUI (`192.168.29.42:8085`)**.

---

## 1. Multi-Bot Resource & Port Allocation Plan

Your Oracle Cloud VM (`1 GB RAM + 4 GB Swap`) uses ~350–400 MB RAM for Bot 1. Each additional Freqtrade bot container shares the exact same `freqtrade_hmm:custom` Docker image (**zero rebuild time**) and consumes ~180–220 MB of memory—allowing **3 to 4 isolated bots** to run comfortably on your VM.

| Bot Slot | Trading Pair | Container Name | Host Port $\rightarrow$ Container Port | Config File | SQLite Database |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bot 1 (Active)** | `SOL/USDT` | `freqtrade_bot1` | `8089:8085` | `config_hmm_sol.json` | `trades_bot1.sqlite` |
| **Bot 2 (Next)** | `BTC/USDT` | `freqtrade_bot2` | `8090:8085` | `config_hmm_btc.json` | `trades_bot2.sqlite` |
| **Bot 3 (Future)** | `ETH/USDT` | `freqtrade_bot3` | `8091:8085` | `config_hmm_eth.json` | `trades_bot3.sqlite` |
| **Bot 4 (Future)** | `XRP/USDT` | `freqtrade_bot4` | `8092:8085` | `config_hmm_xrp.json` | `trades_bot4.sqlite` |

> **Golden Rule of Isolation:** Every bot **must** have its own unique **host port**, **config file**, **SQLite database file**, **log file**, and **strategy class name** (or pair-specific model loader). Never share a SQLite database between two running containers.

---

## 2. Step 1: Train & Backtest the New Pair Locally (`divyaharihost`)

Never reuse `SOL/USDT` `.joblib` models or percentage stops on `BTC/USDT` or `ETH/USDT`.

1. **Download historical data on `divyaharihost` (`192.168.29.42`):**
   ```bash
   cd ~/ft_userdata
   docker compose run --rm --entrypoint freqtrade freqtrade_ui download-data \
     --exchange bybit --pairs BTC/USDT \
     --timeframes 15m 4h 1d --timerange 20211001- \
     --config /freqtrade/user_data/config_hmm_sol.json
   ```
2. **Generate pair-specific HMM bundles:**
   * `hmm_bundle_BTC_USDT_1d.joblib`
   * `hmm_bundle_BTC_USDT_4h.joblib`
3. **Create a dedicated strategy class (e.g., `BtcHmmBellCurveStrategy.py`):**
   * Load `hmm_bundle_BTC_USDT_1d.joblib` and `hmm_bundle_BTC_USDT_4h.joblib`.
   * Scale percentage stops and 40/30/30 partial-exit levels to the asset's volatility (see `HMM_Spot_Strategy_Playbook.md` Section 7: e.g., `-5.0%` catastrophe stop and `+4.5%` / `+9.0%` partial targets for `BTC/USDT`).
   * Verify **Combined 3-Era Profit Factor > 1.55** and **Blind OOS Post-Tax PnL > 0** at `--fee 0.00118 --cache none`.

---

## 3. Step 2: Transfer New Strategy & Models to Oracle Cloud

From `divyaharihost`, upload only the new strategy file and its two `.joblib` bundles to `140.245.200.159`:

```bash
scp -i <ORACLE_SSH_KEY> ~/ft_userdata/user_data/strategies/BtcHmmBellCurveStrategy.py \
  ubuntu@140.245.200.159:~/ft_sol_bot/user_data/strategies/

scp -i <ORACLE_SSH_KEY> ~/ft_userdata/user_data/models/hmm_bundle_BTC_USDT_1d.joblib \
  ~/ft_userdata/user_data/models/hmm_bundle_BTC_USDT_4h.joblib \
  ubuntu@140.245.200.159:~/ft_sol_bot/user_data/models/
```

---

## 4. Step 3: Create Dedicated Config File (`config_hmm_btc.json`)

On Oracle Cloud (`140.245.200.159`), clone `config_hmm_sol.json` and update only the pair-specific fields:

```bash
cp ~/ft_sol_bot/user_data/config_hmm_sol.json ~/ft_sol_bot/user_data/config_hmm_btc.json
```

Edit `~/ft_sol_bot/user_data/config_hmm_btc.json` and change these **4 fields**:
1. **`"pair_whitelist"`:** Change `["SOL/USDT"]` to `["BTC/USDT"]`.
2. **`"bot_name"`:** Change to `"freqtrade_hmm_btc_oracle"` (so Telegram notifications clearly identify which bot triggered an order).
3. **`"dry_run"` / `"dry_run_wallet"`:** Start every new pair with `"dry_run": true` and `"dry_run_wallet": 1000`.
4. **`"CORS_origins"` & `"api_server"`:** Keep `"listen_port": 8085` (Docker maps external port `8090` to internal `8085`) and keep `"http://192.168.29.42:8085"` in `"CORS_origins"`.

*(Tip: You can reuse the same Telegram `token` and `chat_id` across all bots—Freqtrade automatically prefixes every message with `bot_name`—or create a separate `@BotFather` bot per coin if you want separate chat threads.)*

Fix file permissions so container `UID 1000` can read the new files:
```bash
sudo chown -R 1000:$(id -g) ~/ft_sol_bot/user_data
```

---

## 5. Step 4: Add Service Block to `~/ft_sol_bot/docker-compose.yml`

Append `freqtrade_bot2` to `~/ft_sol_bot/docker-compose.yml`. Notice it reuses `image: freqtrade_hmm:custom` directly—no `build:` block or compilation needed:

```yaml
services:
  freqtrade_bot1:
    build:
      context: .
      dockerfile: Dockerfile.custom
    image: freqtrade_hmm:custom
    restart: unless-stopped
    container_name: freqtrade_bot1
    volumes:
      - "./user_data:/freqtrade/user_data"
    ports:
      - "8089:8085"
    command: >
      trade
      --logfile /freqtrade/user_data/logs/freqtrade_bot1.log
      --db-url sqlite:////freqtrade/user_data/trades_bot1.sqlite
      --config /freqtrade/user_data/config_hmm_sol.json
      --strategy SolHmmBellCurveStrategy

  freqtrade_bot2:
    image: freqtrade_hmm:custom
    restart: unless-stopped
    container_name: freqtrade_bot2
    volumes:
      - "./user_data:/freqtrade/user_data"
    ports:
      - "8090:8085"
    command: >
      trade
      --logfile /freqtrade/user_data/logs/freqtrade_bot2.log
      --db-url sqlite:////freqtrade/user_data/trades_bot2.sqlite
      --config /freqtrade/user_data/config_hmm_btc.json
      --strategy BtcHmmBellCurveStrategy
```

---

## 6. Step 5: Open the New Port (`8090`) in Oracle VCN & Ubuntu Firewall

1. **Oracle Cloud Console:**
   * Open **VCN `vcn-20261001-1641` $\rightarrow$ Security $\rightarrow$ `Default Security List for vcn-20261001-1641` $\rightarrow$ Add Ingress Rules**:
     * **Source CIDR:** `49.37.152.212/32`
     * **IP Protocol:** `TCP`
     * **Destination Port Range:** `8090`
     * **Description:** `FreqUI Bot 2 (BTC)`
2. **Oracle Ubuntu `iptables`:**
   ```bash
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 8090 -j ACCEPT
   sudo netfilter-persistent save
   ```

---

## 7. Step 6: Start Bot 2 Without Interrupting Bot 1 & Add to FreqUI

1. **Launch only `freqtrade_bot2` (leaves `freqtrade_bot1` running uninterrupted):**
   ```bash
   cd ~/ft_sol_bot
   docker compose up -d freqtrade_bot2
   docker compose logs -f --tail=100 freqtrade_bot2
   ```
2. **Verify ping and memory headroom:**
   ```bash
   free -h
   # From Raspberry Pi (192.168.29.42):
   curl -s http://140.245.200.159:8090/api/v1/ping
   ```
3. **Add Bot 2 in FreqUI (`http://192.168.29.42:8085`):**
   * Click the top-left bot dropdown $\rightarrow$ **Add new bot**:
     * **Bot Name:** `BTC HMM v25 (Oracle)`
     * **API URL:** `http://140.245.200.159:8090`
     * **Username:** `freqtrader`
     * **Password:** `<API_PASSWORD>`
   * You can now switch between `SOL HMM v25 (Oracle)` and `BTC HMM v25 (Oracle)` in one click from your Surface Pro or Raspberry Pi.