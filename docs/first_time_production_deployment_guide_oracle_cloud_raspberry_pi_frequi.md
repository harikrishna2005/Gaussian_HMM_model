# First-Time Production Deployment Guide (`SOL/USDT` HMM Bot)

This runbook documents the complete, end-to-end setup for deploying your first Freqtrade HMM bot (`SolHmmBellCurveStrategy v25.0`) on Oracle Cloud and monitoring it via your Raspberry Pi FreqUI (`192.168.29.42:8085`) from any LAN device (such as your Surface Pro).

---

## 1. Fixed Network Topology Reference

| Node | Role | Static IP / Endpoint | Port |
| :--- | :--- | :--- | :--- |
| **Oracle Cloud VM (`myvncname`)** | Runs headless trading bot container (`freqtrade_bot1`) | `140.245.200.159` | Host `8089` $\rightarrow$ Container `8085` |
| **Raspberry Pi (`divyaharihost`)** | Hosts centralized FreqUI web server on LAN | `192.168.29.42` | `8085` (`http://192.168.29.42:8085`) |
| **Home Internet Gateway** | Outbound public IP whitelisted in Oracle VCN | `49.37.152.212/32` | Ingress allowed to TCP `8089` |
| **Surface Pro / LAN Devices** | Browser client accessing FreqUI over Wi-Fi | `192.168.29.x` | Connects via `http://192.168.29.42:8085` |

---

## 2. Step 1: Oracle Cloud VM OS & Swap Preparation

On a fresh `1 GB RAM` Oracle Cloud Ubuntu VM (`VM.Standard.E2.1.Micro`), configure a **4 GB Swap file** so `hmmlearn` compiles cleanly and runtime memory stays stable.

### 2.1 Create Persistent 4 GB Swap
```bash
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
sudo sysctl vm.swappiness=10
echo 'vm.swappiness=10' | sudo tee -a /etc/sysctl.conf
free -h
```

### 2.2 Install Docker & Docker Compose (If Not Pre-Installed)
```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl gnupg iptables-persistent
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
newgrp docker
```

### 2.3 Create Directory Structure & Set Container Permissions (`UID 1000`)
Freqtrade runs inside Docker as `ftuser` (`UID 1000`). Setting ownership upfront prevents `PermissionError` on log and SQLite database creation:
```bash
mkdir -p ~/ft_sol_bot/user_data/{models,strategies,logs}
sudo chown -R 1000:$(id -g) ~/ft_sol_bot/user_data
sudo chmod -R 775 ~/ft_sol_bot/user_data
```

---

## 3. Step 2: Transfer Strategy, Models & Build File from Raspberry Pi

You do **not** need to transfer `.feather` candle history or retrain `.joblib` models on the cloud VM. From `divyaharihost` (`192.168.29.42`), transfer the 4 core files to `140.245.200.159`:

```bash
scp -i <ORACLE_SSH_KEY> ~/ft_userdata/Dockerfile.custom \
  ubuntu@140.245.200.159:~/ft_sol_bot/Dockerfile.custom

scp -i <ORACLE_SSH_KEY> ~/ft_userdata/user_data/strategies/SolHmmBellCurveStrategy.py \
  ubuntu@140.245.200.159:~/ft_sol_bot/user_data/strategies/SolHmmBellCurveStrategy.py

scp -i <ORACLE_SSH_KEY> ~/ft_userdata/user_data/models/hmm_bundle_SOL_USDT_1d.joblib \
  ~/ft_userdata/user_data/models/hmm_bundle_SOL_USDT_4h.joblib \
  ubuntu@140.245.200.159:~/ft_sol_bot/user_data/models/
```

---

## 4. Step 3: Create `docker-compose.yml` & `config_hmm_sol.json`

### 4.1 `~/ft_sol_bot/docker-compose.yml`
Runs a single memory-efficient trading container on Oracle Cloud (saving ~400 MB RAM by using your Raspberry Pi for FreqUI):

```bash
cat << 'EOF' > ~/ft_sol_bot/docker-compose.yml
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
EOF
```

### 4.2 `~/ft_sol_bot/user_data/config_hmm_sol.json`
Create the configuration file (replace `<TELEGRAM_BOT_TOKEN>`, `<TELEGRAM_CHAT_ID>`, and `<API_PASSWORD>`):

```bash
cat << 'EOF' > ~/ft_sol_bot/user_data/config_hmm_sol.json
{
    "$schema": "https://schema.freqtrade.io/schema.json",
    "max_open_trades": 1,
    "stake_currency": "USDT",
    "stake_amount": "unlimited",
    "tradable_balance_ratio": 0.95,
    "fiat_display_currency": "USD",
    "dry_run": true,
    "dry_run_wallet": 1000,
    "timeframe": "15m",
    "fee": 0.00118,
    "cancel_open_orders_on_exit": false,
    "trading_mode": "spot",
    "margin_mode": "",
    "unfilledtimeout": {
        "entry": 10,
        "exit": 10,
        "exit_timeout_count": 0,
        "unit": "minutes"
    },
    "entry_pricing": {
        "price_side": "same",
        "use_order_book": true,
        "order_book_top": 1,
        "price_last_balance": 0.0,
        "check_depth_of_market": {
            "enabled": false,
            "bids_to_ask_delta": 1
        }
    },
    "exit_pricing": {
        "price_side": "same",
        "use_order_book": true,
        "order_book_top": 1
    },
    "exchange": {
        "name": "bybit",
        "api_key": "",
        "secret": "",
        "ccxt_config": {},
        "ccxt_async_config": {},
        "pair_whitelist": [
            "SOL/USDT"
        ],
        "pair_blacklist": []
    },
    "pairlists": [
        {
            "method": "StaticPairList"
        }
    ],
    "dataformat_ohlcv": "feather",
    "telegram": {
        "enabled": true,
        "token": "<TELEGRAM_BOT_TOKEN>",
        "chat_id": "<TELEGRAM_CHAT_ID>",
        "notification_settings": {
            "status": "on",
            "warning": "on",
            "startup": "on",
            "entry": "on",
            "entry_fill": "on",
            "entry_cancel": "on",
            "exit": "on",
            "exit_fill": "on",
            "exit_cancel": "on",
            "protection_trigger": "on",
            "protection_trigger_global": "on",
            "show_candle": "off"
        }
    },
    "api_server": {
        "enabled": true,
        "listen_ip_address": "0.0.0.0",
        "listen_port": 8085,
        "verbosity": "error",
        "enable_openapi": false,
        "jwt_secret_key": "246cfcaebd5b50c662ba6d7a2c4d0831a18e5a98e6b3e9bd280513fdefdb33ad",
        "ws_token": "ec-Frt0hppcTWsoIOm71KzAam7ISQ6amPg",
        "CORS_origins": [
            "http://127.0.0.1:8085",
            "http://localhost:8085",
            "http://192.168.29.42:8085"
        ],
        "username": "freqtrader",
        "password": "<API_PASSWORD>"
    },
    "bot_name": "freqtrade_hmm_sol_oracle",
    "initial_state": "running",
    "force_entry_enable": false,
    "internals": {
        "process_throttle_secs": 5
    }
}
EOF
sudo chown -R 1000:$(id -g) ~/ft_sol_bot/user_data
```

---

## 5. Step 4: Firewall & Network Configuration

### 5.1 Oracle Cloud VCN Security List
1. Go to **Oracle Cloud Console $\rightarrow$ Networking $\rightarrow$ Virtual Cloud Networks $\rightarrow$ `vcn-20261001-1641` $\rightarrow$ Security $\rightarrow$ `Default Security List for vcn-20261001-1641`**.
2. Click **Add Ingress Rules** and enter:
   * **Source Type:** `CIDR`
   * **Source CIDR:** `49.37.152.212/32`
   * **IP Protocol:** `TCP`
   * **Destination Port Range:** `8089`
   * **Description:** `FreqUI access`

### 5.2 Oracle Ubuntu OS Firewall (`iptables`)
```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 8089 -j ACCEPT
sudo netfilter-persistent save
```

---

## 6. Step 5: Build, Launch & Connect FreqUI

1. **Build and start the bot on Oracle Cloud (`140.245.200.159`):**
   ```bash
   cd ~/ft_sol_bot
   docker compose up -d --build
   docker compose logs -f --tail=100 freqtrade_bot1
   ```
   Verify `Loaded SolHmmBellCurveStrategy v25.0`, `Bot heartbeat ... state='RUNNING'`, and your Telegram startup message.

2. **Verify ping from Raspberry Pi (`192.168.29.42`):**
   ```bash
   curl -s http://140.245.200.159:8089/api/v1/ping
   # Expected: {"status":"pong"}
   ```

3. **Connect in FreqUI (from Surface Pro or Raspberry Pi browser):**
   * Navigate to **`http://192.168.29.42:8085`**.
   * Click **Login** (or top-left bot selector $\rightarrow$ **Add new bot**):
     * **Bot Name:** `SOL HMM v25 (Oracle)`
     * **API URL:** `http://140.245.200.159:8089`
     * **Username:** `freqtrader`
     * **Password:** `<API_PASSWORD>`

---

## 7. Step 6: Transitioning from Dry-Run to Live Production Capital

After 2–4 weeks of clean Dry-Run monitoring, follow these exact precautions when switching `"dry_run": false`:

1. **Bybit API Key Permissions (Spot Only, Zero Withdrawals):**
   * Create a dedicated Bybit API key restricted to **Unified Trading / Spot Trade** only (**never** enable Withdrawals or Internal Transfers).
   * Bind the API key's IP whitelist strictly to **`140.245.200.159`**.
2. **Match `BASE_CAPITAL` in `SolHmmBellCurveStrategy.py`:**
   * Update `BASE_CAPITAL` (e.g., `1000.0`) so the Profit Vault cap (`BASE_CAPITAL * 1.10`) matches your actual live USDT allocation.
3. **Indian VDA 1% TDS Spot Buffer & Minimum Order Check:**
   * Bybit deducts **1% TDS + 0.118% fee/GST** directly from the received `SOL` on entry. Keep an idle buffer of **~1.5% of your stake in `SOL`** inside your Bybit spot wallet so automated sell orders never fail due to a 1% post-TDS coin shortfall.
   * Run one small live test trade (`~40 USDT` minimum so a `30%` partial exit exceeds Bybit's `~5 USDT` minimum spot order size) before scaling to full capital.