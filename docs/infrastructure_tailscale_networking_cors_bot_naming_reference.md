# Infrastructure, Tailscale Networking, CORS & Bot Naming Reference

**Purpose:** Master architectural reference documenting hardware specifications, static LAN and Tailscale mesh IP addresses, `CORS_origins` rules, FreqUI access URLs, canonical bot naming conventions, and India tax/exchange constraints. Share this file with any LLM when generating Freqtrade configs, `docker-compose.yml` files, or deployment scripts.

---

## 1. Server & Device Inventory (Network Topology)

All three machines are joined to the same **Tailscale private mesh network** (`hari2012e@`), eliminating any dependency on dynamic residential ISP public IPv4 rotation.

| Device Role | Hostname | OS / Architecture | Hardware Specs | Local LAN IP | Tailscale IP (`100.x.y.z`) | Public IP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cloud Bot Server** | `myvncname` | Ubuntu Linux (`x86_64`) | Oracle Cloud Always Free (`VM.Standard.E2.1.Micro`, 1 GB RAM + 4 GB Swap, 45 GB Disk, Hyderabad Region) | VCN Private Subnet | **`100.70.116.2`** | `140.245.200.159` *(Port `8089` locked down; access via Tailscale)* |
| **Home UI & Dev Server** | `divyaharihost` | Linux (`aarch64` / Raspberry Pi) | Raspberry Pi running centralized `freqtrade_ui` (`:8085`), dry-run bots, and local Grafana/Prometheus/Immich stack | **`192.168.29.42`** | **`100.80.187.59`** | Dynamic Residential ISP *(Not needed due to Tailscale)* |
| **Client Workstation** | `divyahari` | Windows (`x86_64`) | Microsoft Surface Pro laptop (Browser client for FreqUI + local strategy workspace) | `192.168.29.x` (Wi-Fi) | **`100.99.164.52`** | Dynamic Residential ISP |

---

## 2. How to Access FreqUI from Surface Pro (`divyahari`)

FreqUI is hosted centrally on the Raspberry Pi (`divyaharihost`) via the `freqtrade_ui` Docker container on port **`8085`**.

* **When Surface Pro is on Home Wi-Fi (`192.168.29.x`):**
  Open **`http://192.168.29.42:8085`**
* **When Surface Pro is Away from Home (Mobile Hotspot / Travel / Office):**
  Ensure Tailscale is connected on Windows and open **`http://100.80.187.59:8085`**

> **Important Protocol Rule:** Always use **`http://`** (never `https://`). Loading FreqUI over `https://` causes browsers to block `http://100.70.116.2:8089` API calls as mixed content.

---

## 3. `CORS_origins` & FreqUI Bot Connection Matrix

### 3.1 How Browser CORS Works in This Architecture
When you open FreqUI in your Surface Pro browser, **your browser** (not the Raspberry Pi backend) makes direct REST API requests to each bot's `api_server` URL. Therefore, every bot's `config_*.json` must whitelist the **exact URL shown in your browser's address bar** (protocol + IP + port, with **no trailing slash**).

### 3.2 Standard `CORS_origins` Block (Copy-Paste Into Every Bot Config)
Include this exact array in every bot config—whether the bot runs on **Oracle Cloud (`myvncname`)** or **Raspberry Pi (`divyaharihost`)**:

```json
"CORS_origins": [
    "http://127.0.0.1:8085",
    "http://localhost:8085",
    "http://192.168.29.42:8085",
    "http://100.80.187.59:8085"
]
```

### 3.3 Which API URL to Enter in FreqUI (`Add new bot`)
Inside FreqUI (`http://192.168.29.42:8085` or `http://100.80.187.59:8085`), click the top-left bot dropdown $\rightarrow$ **Add new bot** and use the bot's **Tailscale IP + Host Port**:

| Where the Bot Container Runs | Container Internal Port | Host Mapped Port | API URL to Enter in FreqUI |
| :--- | :--- | :--- | :--- |
| **Oracle Cloud (`myvncname`) — Bot 1** | `8085` | `8089` | **`http://100.70.116.2:8089`** |
| **Oracle Cloud (`myvncname`) — Bot 2** | `8085` | `8090` | **`http://100.70.116.2:8090`** |
| **Oracle Cloud (`myvncname`) — Bot 3** | `8085` | `8091` | **`http://100.70.116.2:8091`** |
| **Raspberry Pi (`divyaharihost`) — Dry Bot 1** | `8085` | `8086` | **`http://100.80.187.59:8086`** *(works both on LAN and away)* |
| **Raspberry Pi (`divyaharihost`) — Dry Bot 2** | `8085` | `8087` | **`http://100.80.187.59:8087`** |

*Note: Inside every `config_*.json`, keep `"listen_ip_address": "0.0.0.0"` and `"listen_port": 8085`. External port differentiation (`8089`, `8090`, `8086`, etc.) is handled by Docker's `ports:` mapping in `docker-compose.yml`.*

---

## 4. Standardized Bot Naming Convention

Every bot uses a strict 5-segment canonical identifier across **all** artifacts so configs, databases, logs, containers, and Telegram alerts never collide:

```text
<3char_server>_<3char_exchange>_<dry/prod>_<pair_or_basket>_<model_strategy>
```

### 4.1 Segment Dictionary
1. **`<3char_server>`:**
   * `ora` = Oracle Cloud (`myvncname` / `100.70.116.2`)
   * `rpi` = Raspberry Pi (`divyaharihost` / `100.80.187.59`)
   * `win` = Surface Pro local test (`divyahari` / `100.99.164.52`)
2. **`<3char_exchange>`:**
   * `byb` = Bybit Spot
   * `bin` = Binance Spot
   * `cdx` = CoinDCX
3. **`<dry/prod>`:**
   * `dry` = Dry-Run simulated wallet (`"dry_run": true`)
   * `prod` = Live real-money trading (`"dry_run": false`)
4. **`<pair_or_basket>`:**
   * Single-pair bots: Uppercase pair without slash (e.g., `SOLUSDT`, `BTCUSDT`, `ETHUSDT`).
   * Multi-currency bots: Use `MULTI` (general multi-pair list), `MAJORS` (curated large-caps), or `TOP10` (dynamic volume pairlist).
5. **`<model_strategy>`:**
   * Compact alphanumeric tag identifying the model/strategy version (e.g., `hmmv25`, `hmmgrid01`, `dca01`).

### 4.2 Artifact Naming Template (Example: `ora_byb_prod_SOLUSDT_hmmv25`)

| Artifact | Standardized Naming Pattern | Concrete Example |
| :--- | :--- | :--- |
| **JSON `bot_name`** | `<CANONICAL_ID>` | `ora_byb_prod_SOLUSDT_hmmv25` |
| **Docker Service & Container** | `<CANONICAL_ID>` | `ora_byb_prod_SOLUSDT_hmmv25` |
| **Config File** | `config_<CANONICAL_ID>.json` | `config_ora_byb_prod_SOLUSDT_hmmv25.json` |
| **SQLite Database (`--db-url`)** | `trades_<CANONICAL_ID>.sqlite` | `trades_ora_byb_prod_SOLUSDT_hmmv25.sqlite` |
| **Log File (`--logfile`)** | `<CANONICAL_ID>.log` | `ora_byb_prod_SOLUSDT_hmmv25.log` |

---

## 5. Critical Technical & Operational Rules for LLMs

When asking an LLM to generate a new bot config, `docker-compose.yml` service, or strategy file, include these constraints:

1. **Docker Container User Permissions (`UID 1000`):**
   * Official Freqtrade Docker images execute as `ftuser` (`UID 1000`). Any mounted `user_data` directory on Oracle Cloud or Raspberry Pi must have `sudo chown -R 1000:$(id -g) <path>/user_data` applied, otherwise the container crashes with `PermissionError` on startup.
2. **Oracle Cloud Capacity & Memory Budget:**
   * `myvncname` (`1 GB RAM + 4 GB Swap`) uses `~400 MB` baseline + `~430 MB` per bot container. Run at most **3 to 4 bots total** on this VM, reuse the pre-built `freqtrade_hmm:custom` image (never rebuild per bot), and set `mem_limit: 650m` per service in `docker-compose.yml`.
3. **Database & Port Isolation:**
   * Never share a `.sqlite` database file or host port between two running containers. Every service in `docker-compose.yml` must specify unique `--logfile`, `--db-url`, `--config`, and external host port (`8089`, `8090`, `8091` on Oracle; `8086`, `8087` on Raspberry Pi).
4. **India VDA Tax & Exchange Fee Rules (`Bybit Spot`):**
   * **Trading Fee:** `0.10%` maker/taker + `18%` GST = **`0.118%` per side** (`--fee 0.00118` in all backtests).
   * **Section 115BBH Tax:** `30%` flat tax + `4%` cess = **`31.2%` on every profitable trade with zero loss offset** against losing trades. Strategies must target **Profit Factor `> 1.46`** just to break even post-tax.
   * **1% VDA TDS Spot Buffer:** On live Spot buys, Bybit deducts 1% TDS directly from the acquired base coin (e.g., `SOL`). Maintain an idle `~1.5%` buffer of the base coin in the Spot wallet so full-position sell orders never fail due to insufficient coin balance.
5. **Bybit API Key Security (Production Only):**
   * Enable **Spot Trade only** (never Withdrawals or Transfers) and restrict API key IP access strictly to Oracle Cloud's public egress IP (**`140.245.200.159`**), since outbound exchange API traffic exits via Oracle's public gateway rather than Tailscale.
6. **Surface Pro Multi-Bot Workspace Layout:**
   * Keep one shared `shared_data/` folder for historical `.feather` candle downloads and isolate each bot in its own deployment-ready folder (`bots/<CANONICAL_ID>/`) with Linux `LF` line endings so any bot folder can be copied directly to `myvncname` or `divyaharihost`.