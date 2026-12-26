
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import sqlite3, json, re
from datetime import datetime, date, timedelta, timezone
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "trades.db"
st.set_page_config(page_title="Groww Options Research Assistant", page_icon="📈", layout="wide")

# Broad F&O watchlist starter universe. The app also accepts a custom CSV/watchlist.
# Verify current F&O eligibility and contract availability in Breeze/Groww before trading.
FO_STOCKS = sorted(set("""
360ONE AARTIIND ABB ABBOTINDIA ABCAPITAL ABFRL ACC ADANIENSOL ADANIENT ADANIPORTS
ALKEM AMBUJACEM ANGELONE APOLLOHOSP APOLLOTYRE ASHOKLEY ASIANPAINT ASTRAL ATGL
AUBANK AUROPHARMA AXISBANK BAJAJ-AUTO BAJAJFINSV BAJFINANCE BALKRISIND BANDHANBNK
BANKBARODA BANKINDIA BATAINDIA BEL BERGEPAINT BHARATFORG BHARTIARTL BHEL BIOCON
BOSCHLTD BPCL BRITANNIA BSE CANBK CANFINHOME CHAMBLFERT CHOLAFIN CIPLA COALINDIA
COFORGE COLPAL CONCOR CROMPTON CUMMINSIND CYIENT DABUR DALBHARAT DEEPAKNTR DELHIVERY
DIVISLAB DIXON DLF DRREDDY EICHERMOT ESCORTS EXIDEIND FEDERALBNK GAIL GLENMARK
GMRAIRPORT GODREJCP GODREJPROP GRASIM GRANULES HAVELLS HCLTECH HDFCAMC HDFCBANK
HDFCLIFE HEROMOTOCO HFCL HINDALCO HINDCOPPER HINDPETRO HINDUNILVR HUDCO ICICIBANK
ICICIGI ICICIPRULI IDEA IDFCFIRSTB IEX IGIL INDHOTEL INDIANB INDIGO INDUSINDBK
INDUSTOWER INFY INOXWIND IOC IREDA IRCTC ITC JINDALSTEL JIOFIN JSWENERGY JSWSTEEL
JUBLFOOD KALYANKJIL KOTAKBANK KPITTECH LALPATHLAB LAURUSLABS LIC LIC housing LICHSGFIN
LODHA LT LTIM LTTS LUPIN M&M MANKIND MARICO MARUTI MAXHEALTH MCX METROPOLIS
MFSL MOTHERSON MPHASIS MUTHOOTFIN NATIONALUM NAUKRI NBCC NCC NESTLEIND NHPC
NMDC NTPC OBEROIRLTY OFSS OIL ONGC PAGEIND PERSISTENT PETRONET PFC PIDILITIND
PIIND PNB POLICYBZR POLYCAB POWERGRID PRESTIGE PVRINOX RAMCOCEM RBLBANK RECLTD
RELIANCE SAIL SBICARD SBILIFE SBIN SHREECEM SHRIRAMFIN SIEMENS SONACOMS SRF
SUNPHARMA SUPREMEIND SYNGENE TATACHEM TATACOMM TATACONSUM TATAELXSI TATAMOTORS
TATAPOWER TATASTEEL TCS TECHM TITAGARH TITAN TORNTPHARM TRENT TVSMOTOR UBL
ULTRACEMCO UNIONBANK UNITDSPR UNOMINDA UPL VBL VEDL VOLTAS WIPRO YESBANK ZOMATO
""".split()))

INDEXES = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, underlying TEXT,
            contract TEXT, action TEXT, expiry TEXT, strike REAL, premium REAL,
            stop REAL, target1 REAL, target2 REAL, qty INTEGER, notes TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, instrument_type TEXT,
            symbol TEXT, description TEXT, side TEXT, entry REAL, qty INTEGER,
            stop REAL, target1 REAL, target2 REAL, timeframe TEXT, status TEXT DEFAULT 'OPEN',
            last_price REAL, last_checked TEXT, notes TEXT)""")
init_db()

def flatten_yf(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(ticker):
    try:
        df = yf.download(ticker, period="1y", interval="1d", auto_adjust=True, progress=False, threads=False)
        if df is None or df.empty: return pd.DataFrame()
        df = flatten_yf(df)
        needed = ["Open","High","Low","Close"]
        if not all(c in df.columns for c in needed): return pd.DataFrame()
        if "Volume" not in df.columns: df["Volume"] = 0
        return df[needed+["Volume"]].dropna()
    except Exception:
        return pd.DataFrame()

def analyze(ticker, symbol, index=False):
    raw=fetch_history(ticker)
    if raw.empty or len(raw)<60: return None
    d=raw.copy()
    c,h,l,v=d.Close.astype(float),d.High.astype(float),d.Low.astype(float),d.Volume.astype(float)
    d["ema20"]=c.ewm(span=20,adjust=False).mean()
    d["ema50"]=c.ewm(span=50,adjust=False).mean()
    delta=c.diff(); gain=delta.clip(lower=0).rolling(14).mean(); loss=(-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"]=100-100/(1+gain/loss.replace(0,np.nan))
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    d["atr"]=tr.rolling(14).mean()
    d["volavg"]=v.shift(1).rolling(20).mean()
    d["high20"]=h.shift(1).rolling(20).max(); d["low20"]=l.shift(1).rolling(20).min()
    d=d.dropna()
    if d.empty: return None
    r=d.iloc[-1]; close=float(r.Close); ema20=float(r.ema20); ema50=float(r.ema50); rsi=float(r.rsi); atr=float(r.atr)
    volavg=float(r.volavg); volume=float(r.Volume)
    relvol=volume/volavg if volavg>0 else np.nan
    vol_ok=relvol>=1.2 if pd.notna(relvol) else False
    bull=[close>ema20,ema20>ema50,50<=rsi<=68,close>float(r.high20),vol_ok]
    bear=[close<ema20,ema20<ema50,32<=rsi<=50,close<float(r.low20),vol_ok]
    bs,ss=sum(bull),sum(bear)
    if bs>=4 and bs>ss:
        direction,side="BULLISH","call"; status="STRONG BULLISH" if bs==5 else "BULLISH WATCH"
        under_stop=close-2*atr; under_target=close+4*atr
    elif ss>=4 and ss>bs:
        direction,side="BEARISH","put"; status="STRONG BEARISH" if ss==5 else "BEARISH WATCH"
        under_stop=close+2*atr; under_target=close-4*atr
    else:
        direction,side="NEUTRAL",""; status="WAIT"; under_stop=np.nan; under_target=np.nan
    return {"Underlying":symbol,"Data date":d.index[-1].strftime("%Y-%m-%d"),
        "Underlying close":round(close,2),"RSI":round(rsi,1),
        "Underlying volume":int(volume),"20D avg volume":int(volavg),
        "Relative volume":round(relvol,2) if pd.notna(relvol) else np.nan,
        "Bull score":bs,"Bear score":ss,"Direction":direction,"Option side":side.upper() if side else "—",
        "Status":status,"Underlying stop":round(under_stop,2) if pd.notna(under_stop) else np.nan,
        "Underlying target":round(under_target,2) if pd.notna(under_target) else np.nan,
        "_bull":bs,"_bear":ss,"_side":side}

def get_breeze(app_key, secret_key, session_token):
    try:
        from breeze_connect import BreezeConnect
        client=BreezeConnect(api_key=app_key)
        client.generate_session(api_secret=secret_key, session_token=session_token)
        return client, None
    except Exception as e:
        return None, str(e)

def expiry_iso(d):
    return datetime.combine(d, datetime.min.time(), tzinfo=timezone.utc).replace(hour=6).strftime("%Y-%m-%dT%H:%M:%S.000Z")

def option_chain(client, symbol, expiry, right):
    response=client.get_option_chain_quotes(stock_code=symbol, exchange_code="NFO",
        product_type="options", right=right, expiry_date=expiry_iso(expiry))
    if response.get("Error"): raise RuntimeError(str(response["Error"]))
    rows=response.get("Success") or []
    if not rows: return pd.DataFrame()
    df=pd.DataFrame(rows)
    for col in ["strike_price","ltp","best_bid_price","best_offer_price","total_quantity_traded",
                "open_interest","chnge_oi","spot_price","ltp_percent_change"]:
        if col in df: df[col]=pd.to_numeric(df[col],errors="coerce")
    return df

def premium_levels(entry, stop_pct=30, target_pct=45):
    return entry*(1-stop_pct/100), entry*(1+target_pct/100)

def news_feed(query):
    # Google News RSS is used as a headline discovery feed; headlines need human verification.
    import feedparser
    from urllib.parse import quote
    url="https://news.google.com/rss/search?q="+quote(query+" stock India")+ "&hl=en-IN&gl=IN&ceid=IN:en"
    feed=feedparser.parse(url)
    return [{"Headline":e.get("title",""),"Published":e.get("published",""),"Link":e.get("link","")} for e in feed.entries[:8]]

st.title("📈 Groww Trading Assistant v4")
st.caption("Breeze market data • Groww manual execution • Stock + options research • position exit tracking • manual Groww execution")
st.warning("Breeze data is available only after you have an ICICI Direct account and working API credentials. This app never places orders. Verify every contract and quote in Groww before executing.")

with st.sidebar:
    st.header("Breeze data connection")
    app_key=st.text_input("Breeze App Key",type="password")
    secret_key=st.text_input("Breeze Secret Key",type="password")
    session_token=st.text_input("Daily Session Token",type="password")
    st.caption("Credentials stay in this local app session. Never add them to GitHub.")
    connect=st.button("Connect / validate Breeze")
    if connect:
        client,err=get_breeze(app_key,secret_key,session_token)
        if client:
            st.session_state["breeze_connected"]=True
            st.session_state["breeze_client"]=client
            st.success("Breeze connected for this session.")
        else:
            st.session_state["breeze_connected"]=False
            st.error("Connection failed: "+str(err))
    connected=st.session_state.get("breeze_connected",False)
    st.divider()
    st.header("Scanner settings")
    universe=st.radio("Stock universe",["Full F&O starter universe","Custom watchlist"])
    if universe=="Custom watchlist":
        raw=st.text_area("Symbols separated by commas","HAVELLS,RELIANCE,HDFCBANK,ICICIBANK,INFY")
        symbols=sorted(set(x.strip().upper().replace(".NS","") for x in raw.split(",") if x.strip()))
    else:
        symbols=FO_STOCKS
    st.caption(f"{len(symbols)} symbols in selected watchlist. F&O eligibility can change; confirm contract availability.")
    capital=st.number_input("Available trading capital (₹)",min_value=0,value=0,step=5000,
                             help="Enter any amount. Keep 0 if you do not want the app to calculate position size.")
    risk_pct=st.slider("Risk budget per trade (%)",0.25,2.0,0.5,0.25)
    st.caption("Position size is calculated from capital × risk % ÷ entry-to-stop distance. Capital is not fixed.")
    st.caption("Yahoo daily history is a fallback for underlying trend. Breeze is used for live option-chain snapshots.")

tabs=st.tabs(["Ranked trade ideas","Option-chain explorer","Open positions & exits","News","Index signals","Paper journal","Setup & limitations"])

with tabs[0]:
    st.subheader("Ranked F&O stock ideas")
    st.caption("Ranking combines daily underlying trend/relative volume. With Breeze connected, use Option-chain explorer to verify contract liquidity.")
    if st.button("↻ Refresh all underlying data",type="primary"):
        fetch_history.clear(); st.rerun()
    rows=[]; progress=st.progress(0)
    for i,s in enumerate(symbols):
        x=analyze(s+".NS",s)
        if x: rows.append(x)
        progress.progress((i+1)/max(1,len(symbols)))
    progress.empty()
    if rows:
        df=pd.DataFrame(rows).sort_values(["_bull","_bear","Relative volume"],ascending=False,na_position="last")
        st.session_state["scan_rows"]=df.to_dict("records")
        picks=df[(df["_bull"]>=4)|(df["_bear"]>=4)].copy()
        if picks.empty: st.info("No 4/5 directional setup today. WAIT; do not force a trade.")
        else:
            st.markdown("### Directional watchlist")
            st.dataframe(picks[["Underlying","Data date","Underlying close","Relative volume","Bull score","Bear score","Direction","Option side","Status"]],use_container_width=True,hide_index=True)
        with st.expander("Show the complete scanned stock list",expanded=True):
            search=st.text_input("Search scanned symbols",key="scan_search")
            show=df if not search else df[df["Underlying"].str.contains(search.upper(),case=False)]
            st.dataframe(show[["Underlying","Data date","Underlying close","Underlying volume","20D avg volume","Relative volume","Bull score","Bear score","Direction","Option side","Status"]],use_container_width=True,hide_index=True)
        st.caption("Full list contains the app's broad F&O starter universe; not a guarantee every symbol currently has an active stock-option contract.")
    else:
        st.error("No daily history returned. Check internet or reduce watchlist.")

with tabs[1]:
    st.subheader("Live option-chain explorer and contract ranking")
    if not connected:
        st.info("Connect Breeze in the sidebar first. You need ICICI Direct API credentials and a current daily session token.")
    else:
        client=st.session_state["breeze_client"]
        ideas=st.session_state.get("scan_rows",[])
        valid=[r for r in ideas if r.get("_side") in ("call","put")]
        if not valid: st.info("Run the ranked stock scan first. No directional candidates are available.")
        else:
            symbol=st.selectbox("Select candidate", [r["Underlying"] for r in valid])
            chosen=next(r for r in valid if r["Underlying"]==symbol)
            side=chosen["_side"]
            st.write(f"Underlying bias: **{chosen['Direction']}** | Candidate side: **{side.upper()}** | Score {chosen['_bull'] if side=='call' else chosen['_bear']}/5")
            exp=st.date_input("Choose expiry (select an actual listed expiry)",value=date.today()+timedelta(days=14),min_value=date.today())
            if st.button("Fetch live option chain",type="primary"):
                try:
                    chain=option_chain(client,symbol,exp,side)
                    if chain.empty: st.warning("No option-chain rows returned for this symbol/expiry/side. Verify symbol code and expiry in Breeze/Groww.")
                    else:
                        chain["spread_pct"]=np.where(chain["best_offer_price"]>0,
                            (chain["best_offer_price"]-chain["best_bid_price"])/chain["best_offer_price"]*100,np.nan)
                        chain["volume_num"]=pd.to_numeric(chain.get("total_quantity_traded",0),errors="coerce").fillna(0)
                        chain["oi_num"]=pd.to_numeric(chain.get("open_interest",0),errors="coerce").fillna(0)
                        spot=float(pd.to_numeric(chain["spot_price"],errors="coerce").dropna().iloc[0]) if chain["spot_price"].notna().any() else float(chosen["Underlying close"])
                        chain["distance_pct"]=(chain["strike_price"]-spot).abs()/spot*100
                        chain["liquidity_ok"]=(chain["volume_num"]>0)&(chain["oi_num"]>0)&(chain["best_bid_price"]>0)&(chain["best_offer_price"]>0)&(chain["spread_pct"]<=5)
                        chain["activity_score"]=(
                            np.log1p(chain["volume_num"])*0.35+
                            np.log1p(chain["oi_num"])*0.25+
                            (100-chain["spread_pct"].clip(0,100))*0.20+
                            (100-chain["distance_pct"].clip(0,100))*0.20
                        )
                        chain=chain.sort_values(["liquidity_ok","activity_score"],ascending=[False,False])
                        st.session_state["last_chain"]=chain.to_dict("records")
                        st.session_state["last_chain_symbol"]=symbol
                        st.session_state["last_chain_expiry"]=str(exp)
                        st.session_state["last_chain_side"]=side
                        st.dataframe(chain[["strike_price","ltp","best_bid_price","best_offer_price","spread_pct","total_quantity_traded","open_interest","chnge_oi","ltp_percent_change","liquidity_ok","activity_score"]],use_container_width=True,hide_index=True)
                        good=chain[chain["liquidity_ok"] & (chain["ltp"]>0)].copy()
                        if not good.empty:
                            good["distance_pct"]=(good["strike_price"]-spot).abs()/spot*100
                            rec=good.sort_values(["distance_pct","spread_pct"],ascending=[True,True]).iloc[0]
                            entry=float(rec["best_offer_price"])
                            stop,tgt=premium_levels(entry)
                            st.success(f"Most liquid near-ATM candidate: {symbol} {int(rec['strike_price'])} {side.upper()} | expiry {exp}")
                            a,b,c,d=st.columns(4)
                            a.metric("Suggested limit-entry reference",f"₹{entry:.2f}")
                            b.metric("Premium stop reference",f"₹{stop:.2f}")
                            c.metric("Target reference",f"₹{tgt:.2f}")
                            d.metric("Option volume / OI",f"{int(rec['volume_num']):,} / {int(rec['oi_num']):,}")
                            st.warning("Entry is based on current best offer, not a guaranteed fill. Stop/target are illustrative premium percentages, not backtested forecasts. Check the same strike, expiry, bid/ask and volume in Groww immediately before trading.")
                        else:
                            st.error("No contract passed liquidity filters (positive volume/OI/bid/ask and spread ≤5%). NO TRADE.")
                except Exception as e:
                    st.error(f"Breeze option-chain request failed: {e}")
            if st.session_state.get("last_chain_symbol")==symbol:
                st.caption("Last fetched chain is shown above only when fetched; quotes may become stale quickly. Refresh before execution.")



with tabs[2]:
    st.subheader("Open positions & exit manager")
    st.caption("Track positions you already bought manually in Groww. This tool does not read your Groww holdings or place orders.")
    st.info("Price freshness matters. Yahoo Finance quotes may be delayed or unavailable. Confirm the live price in Groww before acting.")

    with st.expander("＋ Add a position you already bought", expanded=True):
        with st.form("add_position_form"):
            c1, c2, c3 = st.columns(3)
            instrument_type = c1.selectbox("Instrument type", ["Cash stock", "Stock option", "Index option"])
            symbol = c2.text_input("Yahoo symbol / underlying", placeholder="e.g. RELIANCE.NS or ^NSEI")
            description = c3.text_input("Contract / description", placeholder="e.g. 2500 CE 29-Jan-2027 (optional)")
            c4, c5, c6 = st.columns(3)
            side = c4.selectbox("Position side", ["LONG", "SHORT"])
            entry = c5.number_input("Your average entry price", min_value=0.01, value=15.42, step=0.01)
            qty = c6.number_input("Quantity / units", min_value=1, value=1, step=1)
            c7, c8, c9 = st.columns(3)
            timeframe = c7.selectbox("Trade timeframe", ["Intraday", "Swing"])
            stop = c8.number_input("Initial stop-loss price", min_value=0.0, value=0.0, step=0.01,
                                   help="Enter your planned invalidation price. 0 means not set.")
            target1 = c9.number_input("Target 1 price", min_value=0.0, value=0.0, step=0.01)
            target2 = st.number_input("Target 2 price", min_value=0.0, value=0.0, step=0.01)
            notes = st.text_input("Notes (optional)")
            submitted = st.form_submit_button("Save position")
            if submitted:
                if not symbol.strip():
                    st.error("Enter a Yahoo Finance symbol or underlying.")
                elif stop <= 0 or target1 <= 0:
                    st.error("Set an initial stop-loss and at least Target 1 before saving. Do not leave risk undefined.")
                elif side == "LONG" and not (stop < entry < target1):
                    st.error("For a LONG position, require stop-loss < entry < target 1.")
                elif side == "SHORT" and not (target1 < entry < stop):
                    st.error("For a SHORT position, require target 1 < entry < stop-loss.")
                else:
                    with sqlite3.connect(DB_PATH) as con:
                        con.execute("""INSERT INTO positions
                            (created,instrument_type,symbol,description,side,entry,qty,stop,target1,target2,
                             timeframe,status,last_price,last_checked,notes)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,'OPEN',NULL,NULL,?)""",
                            (datetime.now().isoformat(timespec="seconds"), instrument_type,
                             symbol.strip().upper(), description.strip(), side, float(entry), int(qty),
                             float(stop), float(target1), float(target2), timeframe, notes.strip()))
                    st.success("Position saved. Use Refresh prices to review its latest available market data.")
                    st.rerun()

    with sqlite3.connect(DB_PATH) as con:
        pos = pd.read_sql_query("SELECT * FROM positions WHERE status='OPEN' ORDER BY id DESC", con)

    if pos.empty:
        st.warning("No open positions saved yet.")
    else:
        if st.button("↻ Refresh available prices for open positions"):
            refreshed = 0
            for _, p in pos.iterrows():
                try:
                    hist = yf.download(p["symbol"], period="5d", interval="5m", auto_adjust=False,
                                       progress=False, threads=False)
                    if hist is None or hist.empty:
                        hist = yf.download(p["symbol"], period="5d", interval="1d", auto_adjust=False,
                                           progress=False, threads=False)
                    if hist is not None and not hist.empty:
                        hist = flatten_yf(hist)
                        price = float(pd.to_numeric(hist["Close"], errors="coerce").dropna().iloc[-1])
                        with sqlite3.connect(DB_PATH) as con:
                            con.execute("UPDATE positions SET last_price=?,last_checked=? WHERE id=?",
                                        (price, datetime.now().isoformat(timespec="seconds"), int(p["id"])))
                        refreshed += 1
                except Exception:
                    pass
            st.success(f"Updated {refreshed} of {len(pos)} positions where a quote was available.")
            st.rerun()

        with sqlite3.connect(DB_PATH) as con:
            pos = pd.read_sql_query("SELECT * FROM positions WHERE status='OPEN' ORDER BY id DESC", con)

        for _, p in pos.iterrows():
            with st.container(border=True):
                st.markdown(f"**{p['symbol']}** — {p['instrument_type']} · {p['timeframe']} · {p['side']}")
                if p["description"]:
                    st.caption(p["description"])
                default_px = float(p["last_price"]) if pd.notna(p["last_price"]) else float(p["entry"])
                px_col, pnl_col, action_col = st.columns(3)
                current = px_col.number_input("Current price (verify in Groww)", min_value=0.0,
                    value=max(0.0, default_px), step=0.01, key=f"px_{int(p['id'])}")
                signed = 1 if p["side"] == "LONG" else -1
                pnl = (current - float(p["entry"])) * int(p["qty"]) * signed
                pnl_pct = ((current / float(p["entry"])) - 1) * 100 * signed if p["entry"] else 0
                pnl_col.metric("Estimated unrealised P&L", f"₹{pnl:,.2f}", f"{pnl_pct:+.2f}%")
                risk_per_unit = abs(float(p["entry"]) - float(p["stop"]))
                reward_per_unit = abs(float(p["target1"]) - float(p["entry"]))
                rr = reward_per_unit / risk_per_unit if risk_per_unit else 0
                action = "HOLD / MONITOR"
                if p["side"] == "LONG":
                    if current <= float(p["stop"]): action = "STOP LEVEL REACHED — REVIEW EXIT"
                    elif current >= float(p["target2"]) and float(p["target2"]) > 0: action = "TARGET 2 REACHED — REVIEW EXIT"
                    elif current >= float(p["target1"]): action = "TARGET 1 REACHED — CONSIDER PARTIAL PROFIT"
                else:
                    if current >= float(p["stop"]): action = "STOP LEVEL REACHED — REVIEW EXIT"
                    elif float(p["target2"]) > 0 and current <= float(p["target2"]): action = "TARGET 2 REACHED — REVIEW EXIT"
                    elif current <= float(p["target1"]): action = "TARGET 1 REACHED — CONSIDER PARTIAL PROFIT"
                action_col.metric("Rule-based status", action)
                st.caption(f"Entry ₹{p['entry']:.2f} · SL ₹{p['stop']:.2f} · T1 ₹{p['target1']:.2f} · "
                           f"T2 ₹{p['target2']:.2f} · Initial reward/risk {rr:.2f}:1 · Qty {int(p['qty'])}")
                if p["last_checked"]:
                    st.caption(f"Last fetched quote: {p['last_checked']} (not guaranteed live).")
                b1, b2, b3 = st.columns(3)
                if b1.button("Save this displayed price", key=f"savepx_{int(p['id'])}"):
                    with sqlite3.connect(DB_PATH) as con:
                        con.execute("UPDATE positions SET last_price=?,last_checked=? WHERE id=?",
                                    (float(current), datetime.now().isoformat(timespec="seconds"), int(p["id"])))
                    st.rerun()
                if b2.button("Mark closed", key=f"close_{int(p['id'])}"):
                    with sqlite3.connect(DB_PATH) as con:
                        con.execute("UPDATE positions SET status='CLOSED' WHERE id=?", (int(p["id"]),))
                    st.rerun()
                if b3.button("Delete position", key=f"del_{int(p['id'])}"):
                    with sqlite3.connect(DB_PATH) as con:
                        con.execute("DELETE FROM positions WHERE id=?", (int(p["id"]),))
                    st.rerun()

    st.divider()
    st.subheader("Dynamic position sizing calculator")
    st.caption("This is a risk-based calculation, not a trade recommendation.")
    q1, q2, q3 = st.columns(3)
    sizing_capital = q1.number_input("Capital available (₹)", min_value=0.0, value=float(capital), step=1000.0, key="sizing_cap")
    sizing_entry = q2.number_input("Planned entry (₹)", min_value=0.01, value=100.0, step=0.01, key="sizing_entry")
    sizing_stop = q3.number_input("Planned stop (₹)", min_value=0.0, value=98.0, step=0.01, key="sizing_stop")
    risk_cash = sizing_capital * risk_pct / 100.0
    distance = abs(sizing_entry - sizing_stop)
    if sizing_capital <= 0:
        st.info("Enter your available capital to calculate quantity.")
    elif sizing_stop <= 0 or distance <= 0:
        st.warning("Enter a valid stop price different from entry.")
    else:
        qty_by_risk = int(risk_cash // distance)
        qty_by_cash = int(sizing_capital // sizing_entry)
        final_qty = max(0, min(qty_by_risk, qty_by_cash))
        st.metric("Maximum quantity by risk and cash", f"{final_qty:,}")
        st.write(f"Risk budget: ₹{risk_cash:,.2f} · Approx. planned loss at stop: ₹{final_qty*distance:,.2f} · "
                 f"Capital required: ₹{final_qty*sizing_entry:,.2f}")
        if final_qty == 0:
            st.warning("NO TRADE SIZE: minimum one unit exceeds the configured risk or capital limit.")


with tabs[3]:
    st.subheader("Company news")
    news_symbol=st.selectbox("News for stock",symbols if symbols else ["RELIANCE"])
    if st.button("Fetch recent headlines"):
        try:
            items=news_feed(news_symbol)
            if not items: st.info("No headlines returned.")
            for item in items:
                st.markdown(f"- [{item['Headline']}]({item['Link']})  \n  <small>{item['Published']}</small>",unsafe_allow_html=True)
        except Exception as e: st.error(f"News feed unavailable: {e}")
    st.caption("Headlines are discovery only. Verify the original report, date, exchange filing and whether the information is already priced in. Sentiment labels are not treated as trade signals.")

with tabs[4]:
    st.subheader("NIFTY / BANKNIFTY context")
    idx=[]
    for name,ticker in INDEXES.items():
        x=analyze(ticker,name,index=True)
        if x: idx.append(x)
    if idx: st.dataframe(pd.DataFrame(idx)[["Underlying","Data date","Underlying close","Relative volume","Bull score","Bear score","Direction","Option side","Status"]],use_container_width=True,hide_index=True)
    else: st.info("Index daily history unavailable.")

with tabs[5]:
    st.subheader("Paper journal")
    with sqlite3.connect(DB_PATH) as con: journal=pd.read_sql_query("SELECT * FROM journal ORDER BY id DESC",con)
    if journal.empty: st.caption("No paper tickets saved yet.")
    else: st.dataframe(journal,use_container_width=True,hide_index=True)

with tabs[6]:
    st.subheader("Setup steps")
    st.markdown("""
1. Open an ICICI Direct account if you do not already have one.
2. Register an app at [Breeze API portal](https://api.icicidirect.com/apiuser/home) and create an App Key and Secret Key.
3. Generate the daily session token using the Breeze login flow. The token expires daily; refresh it when required.
4. Enter App Key, Secret Key and today's Session Token in the app sidebar, then click **Connect / validate Breeze**.
5. Scan stocks, choose a candidate, select a listed expiry and fetch the option chain.
6. Before placing a trade, independently confirm the exact contract and live premium in Groww. Execute manually in Groww.

**Important**
- Breeze option-chain response provides LTP, bid/ask, volume, OI and change in OI. It does not make a profitable trade certain.
- The stock list is a broad F&O starter universe, not a real-time exchange eligibility file. Some names may be expired/removed or unsupported. No returned chain = no recommendation.
- Expiry is deliberately user-selected from the actual listed expiries shown by your broker; this version does not guess a contract expiry.
- Daily underlying trend data still comes from Yahoo Finance. Breeze option-chain snapshots are live/near-live when the market/API is available.
- Option chain quotes can become stale. Always refresh just before execution and compare with Groww.
- The app uses conservative liquidity filters: traded volume > 0, OI > 0, valid bid/ask and spread no more than 5%.
- The displayed premium stop and target are example risk levels (30% stop, 45% target), not statistically validated forecasts.
- Open-position tracking is a manual tracker. It does not connect to Groww holdings or continuously monitor in the background.
- Quote refresh uses Yahoo Finance where available and may be delayed, stale, or unavailable; manually verify in Groww.
- Position exit statuses are rule-based comparisons against levels you entered. They are not adaptive AI forecasts.
- No order placement or broker execution is implemented. Never share API credentials or commit them to GitHub.
""")
    st.markdown("[Official Breeze API documentation](https://api.icicidirect.com/breezeapi/documents/index.html) · [Official Python SDK](https://github.com/Idirect-Tech/Breeze-Python-SDK)")
