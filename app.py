
import streamlit as st
import sqlite3
import pandas as pd
from datetime import datetime, date
from pathlib import Path

DB = "inventory.db"

st.set_page_config(page_title="Inventory & Warehouse Management", page_icon="📦", layout="wide")

# ---------------- DATABASE ----------------
def db():
    return sqlite3.connect(DB, check_same_thread=False)

def init_db():
    con = db()
    cur = con.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS suppliers(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        company TEXT,
        phone TEXT,
        email TEXT,
        address TEXT
    );
    CREATE TABLE IF NOT EXISTS products(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        category TEXT,
        company TEXT,
        quantity INTEGER NOT NULL DEFAULT 0,
        cost_price REAL NOT NULL DEFAULT 0,
        selling_price REAL NOT NULL DEFAULT 0,
        reorder_level INTEGER NOT NULL DEFAULT 5,
        supplier_id INTEGER,
        FOREIGN KEY(supplier_id) REFERENCES suppliers(id)
    );
    CREATE TABLE IF NOT EXISTS purchases(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        supplier_id INTEGER,
        purchase_date TEXT NOT NULL,
        total REAL NOT NULL,
        status TEXT NOT NULL,
        FOREIGN KEY(supplier_id) REFERENCES suppliers(id)
    );
    CREATE TABLE IF NOT EXISTS purchase_items(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        purchase_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        quantity INTEGER NOT NULL,
        unit_cost REAL NOT NULL,
        FOREIGN KEY(purchase_id) REFERENCES purchases(id),
        FOREIGN KEY(product_id) REFERENCES products(id)
    );
    CREATE TABLE IF NOT EXISTS sales(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_name TEXT,
        sale_date TEXT NOT NULL,
        total REAL NOT NULL,
        payment_method TEXT,
        payment_status TEXT
    );
    CREATE TABLE IF NOT EXISTS sale_items(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sale_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        quantity INTEGER NOT NULL,
        unit_price REAL NOT NULL,
        subtotal REAL NOT NULL,
        FOREIGN KEY(sale_id) REFERENCES sales(id),
        FOREIGN KEY(product_id) REFERENCES products(id)
    );
    """)
    # Demo logins: change these passwords before using with real business data.
    cur.execute("INSERT OR IGNORE INTO users(username,password,role) VALUES(?,?,?)",
                ("admin", "admin123", "Admin"))
    cur.execute("INSERT OR IGNORE INTO users(username,password,role) VALUES(?,?,?)",
                ("staff", "staff123", "Staff"))
    # Migration: discount columns (safe to run on an existing database)
    def add_col(table, col, ddl):
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()]
        if col not in cols:
            cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
    add_col("sale_items", "discount_percent", "REAL NOT NULL DEFAULT 0")
    add_col("sale_items", "discount_amount", "REAL NOT NULL DEFAULT 0")
    add_col("sales", "discount_total", "REAL NOT NULL DEFAULT 0")
    add_col("sales", "discount_by", "TEXT")
    cur.execute("INSERT OR IGNORE INTO users(username,password,role) VALUES(?,?,?)",
                ("manager", "manager123", "Manager"))
    con.commit()
    con.close()

def read_df(query, params=()):
    con = db()
    df = pd.read_sql_query(query, con, params=params)
    con.close()
    return df

def execute(query, params=()):
    con = db()
    cur = con.cursor()
    cur.execute(query, params)
    con.commit()
    new_id = cur.lastrowid
    con.close()
    return new_id

def money(x):
    return f"Rs. {float(x):,.2f}"

init_db()


# ---------------- FORECASTING ENGINE ----------------
import math
import numpy as np

def sales_history(days=120):
    """Daily units sold, one column per product id, zero-filled. None if there are no sales."""
    raw = read_df("""SELECT si.product_id AS pid, date(s.sale_date) AS day, SUM(si.quantity) AS units
                     FROM sale_items si JOIN sales s ON s.id=si.sale_id
                     GROUP BY si.product_id, date(s.sale_date)""")
    if raw.empty:
        return None
    raw["day"] = pd.to_datetime(raw["day"])
    end = pd.Timestamp(date.today())
    start = max(raw["day"].min(), end - pd.Timedelta(days=days - 1))
    if start > end:
        return None
    idx = pd.date_range(start, end)
    wide = raw.pivot_table(index="day", columns="pid", values="units", aggfunc="sum")
    return wide.reindex(idx).fillna(0)

def fit_forecast(series, horizon):
    """Exponential smoothing + damped trend + day-of-week pattern. Returns daily units for the next `horizon` days."""
    y = series.astype(float).values
    n = len(y)
    dow = series.index.dayofweek.values
    factors = np.ones(7)
    if n >= 28 and y.mean() > 0:                      # weekday pattern, shrunk toward 1 to avoid over-fitting
        for d in range(7):
            m = y[dow == d]
            if len(m):
                factors[d] = 0.5 + 0.5 * float(np.clip(m.mean() / y.mean(), 0.4, 1.8))
    adj = y / factors[dow]
    level = adj[0]
    for v in adj[1:]:                                 # exponential smoothing (recent days weigh more)
        level = 0.1 * v + 0.9 * level
    recent = adj[-28:]
    slope = float(np.polyfit(np.arange(len(recent)), recent, 1)[0]) if len(recent) >= 14 else 0.0
    cap = 0.015 * max(level, 0.01)
    slope = float(np.clip(slope, -cap, cap))          # keep the trend modest
    future = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon)
    out, damp = [], 0.0
    for k, day in enumerate(future, start=1):
        damp += 0.85 ** k                              # trend fades out over time
        out.append(max(0.0, level + slope * damp) * factors[day.dayofweek])
    return pd.Series(out, index=future)

def backtest_sums(series, holdout=7, max_folds=6):
    """Rolling check on WEEKLY totals: hide a week, forecast it, compare with what really sold;
    repeat for up to 6 weeks. Returns (model_abs_error, simple_avg_abs_error, actual_units), or None."""
    folds = min(max_folds, (len(series) - 14) // holdout)
    if folds < 1:
        return None
    m_err = b_err = actual = 0.0
    for f in range(folds):
        end = len(series) - f * holdout
        train, test = series.iloc[:end - holdout], series.iloc[end - holdout:end]
        pred = float(fit_forecast(train, holdout).sum())
        base = float(train.tail(7).mean() * holdout)
        m_err += abs(float(test.sum()) - pred)
        b_err += abs(float(test.sum()) - base)
        actual += float(test.sum())
    return (m_err, b_err, actual) if actual > 0 else None

def backtest(series):
    r = backtest_sums(series)
    return None if r is None else (r[0] / r[2], r[1] / r[2])

def overall_accuracy(wide, product_ids):
    tot = np.zeros(3)
    for pid_ in product_ids:
        if pid_ in wide.columns:
            r = backtest_sums(wide[pid_])
            if r:
                tot += np.array(r)
    return None if tot[2] == 0 else (tot[0] / tot[2], tot[1] / tot[2])

def stock_plan(products_df, wide, horizon, lead):
    """One row per product: forecast, days of stock left, run-out date, suggested order, status."""
    rows = []
    today_ts = pd.Timestamp(date.today())
    for _, p in products_df.iterrows():
        pid, stock = int(p["id"]), int(p["quantity"])
        s = wide[pid] if (wide is not None and pid in wide.columns) else None
        row = {"id": pid, "Product": p["name"], "Stock": stock}
        if s is None or len(s) < 7 or s.tail(30).sum() == 0:
            row.update({"Avg/day (14d)": 0.0, "Forecast/day": 0.0, "Days left": "-", "Runs out on": "-",
                        "Suggested order": 0, "Status": "No recent sales", "_rank": 3, "_days": 9999})
            rows.append(row)
            continue
        fc = fit_forecast(s, 90)
        cum = fc.cumsum().values
        if stock <= 0:
            days_left = 0.0
        elif (cum >= stock).any():
            i = int(np.argmax(cum >= stock))
            prev = cum[i - 1] if i > 0 else 0.0
            days_left = i + (stock - prev) / max(fc.values[i], 1e-9)
        else:
            days_left = None
        need = math.ceil(fc.iloc[:horizon + lead].sum()) - stock
        if days_left is not None and days_left < lead:
            status, rank = ("🔴 Out of stock" if stock <= 0 else "🔴 Order now"), 0
        elif days_left is not None and days_left < lead + 7:
            status, rank = "🟠 Order soon", 1
        else:
            status, rank = "🟢 OK", 2
        row.update({
            "Avg/day (14d)": round(float(s.tail(14).mean()), 2),
            "Forecast/day": round(float(fc.iloc[:horizon].mean()), 2),
            "Days left": "90+" if days_left is None else f"{days_left:.0f}",
            "Runs out on": "-" if days_left is None else (today_ts + pd.Timedelta(days=int(days_left))).strftime("%d %b %Y"),
            "Suggested order": max(0, int(need)),
            "Status": status, "_rank": rank, "_days": 9999 if days_left is None else days_left})
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["_rank", "_days"]).reset_index(drop=True)

PLAN_COLS = ["Product", "Stock", "Avg/day (14d)", "Forecast/day", "Days left", "Runs out on", "Suggested order", "Status"]

def load_sample_data():
    """Fills an empty system with demo suppliers, products, purchases and ~75 days of sales."""
    import random
    from datetime import timedelta
    random.seed(11)
    suppliers = [
        ("Ali Raza", "TechWorld Distributors", "0300-1234567", "ali@techworld.pk", "Hall Road, Lahore"),
        ("Sana Malik", "Office Mart Pvt Ltd", "0321-7654321", "sana@officemart.pk", "Saddar, Karachi"),
        ("Usman Tariq", "Digital Hub Traders", "0333-1112223", "usman@digitalhub.pk", "Blue Area, Islamabad"),
        ("Hira Fatima", "Home & Living Supplies", "0345-9998887", "hira@homeliving.pk", "Gulberg, Lahore"),
    ]
    # name, category, brand, cost, price, reorder level, supplier index, stock left today
    prods = [
        ("Wireless Mouse", "Accessories", "Logitech", 900, 1400, 10, 0, 18),
        ("Mechanical Keyboard", "Accessories", "Redragon", 4500, 6500, 8, 0, 6),
        ("USB-C Charger 65W", "Accessories", "Anker", 2200, 3200, 10, 0, 22),
        ("27-inch Monitor", "Electronics", "Dell", 28000, 36000, 4, 2, 3),
        ("Laptop Bag", "Accessories", "Targus", 1800, 2800, 6, 2, 14),
        ("Webcam HD 1080p", "Electronics", "Logitech", 5500, 7800, 5, 2, 9),
        ("A4 Paper Ream", "Stationery", "PaperOne", 950, 1250, 20, 1, 45),
        ("Ballpoint Pens (Box of 50)", "Stationery", "Dollar", 450, 700, 15, 1, 12),
        ("Stapler Heavy Duty", "Stationery", "Kangaro", 600, 950, 8, 1, 20),
        ("Office Chair", "Furniture", "Interwood", 11000, 15500, 3, 3, 6),
        ("LED Desk Lamp", "Home", "Philips", 1600, 2400, 6, 3, 11),
        ("External Hard Drive 1TB", "Electronics", "Seagate", 9500, 12500, 5, 2, 7),
    ]
    customers = ["Walk-in Customer", "Ahmed Khan", "Bilal Traders", "City School", "Zainab Stores",
                 "Noor Enterprises", "Kamran Ali", "Fatima Office Solutions", "Green Valley Academy"]
    weights = [10, 5, 7, 2, 5, 3, 12, 9, 6, 1, 5, 3]
    now = datetime.now()

    # Pass 1: invent 75 days of sales (busier on Fridays and Saturdays) and count units sold per product
    sold = [0] * len(prods)
    sales = []
    for d in range(75, -1, -1):
        day = now - timedelta(days=d)
        busy = day.weekday() in (4, 5)
        for _ in range(random.choices([0, 1, 2, 3, 4], [0, 1, 3, 3, 2] if busy else [1, 3, 3, 2, 1])[0]):
            lines, used = [], set()
            for _ in range(random.randint(1, 3)):
                i = random.choices(range(len(prods)), weights)[0]
                if i in used:
                    continue
                used.add(i)
                qty = random.randint(1, 4)
                price = prods[i][4]
                gross = qty * price
                r = random.random()
                if r < 0.20:
                    pct = random.choice([5, 10, 15]); disc = round(gross * pct / 100, 2)
                elif r < 0.35:
                    pct = 0; disc = float(random.choice([100, 200, 500]))
                else:
                    pct = 0; disc = 0.0
                lines.append((i, qty, price, pct, min(disc, gross)))
                sold[i] += qty
            if lines:
                when = day.replace(hour=random.randint(10, 19), minute=random.randint(0, 59), second=0, microsecond=0)
                sales.append((when, random.choice(customers), random.choice(["Cash", "Card", "Bank Transfer"]),
                              random.choices(["Paid", "Unpaid", "Partially Paid"], [8, 1, 1])[0], lines))

    # Pass 2: write everything; each product is bought in exactly the amount that leaves "stock left today"
    con = db()
    cur = con.cursor()
    sup_ids = []
    for sp in suppliers:
        cur.execute("INSERT INTO suppliers(name,company,phone,email,address) VALUES(?,?,?,?,?)", sp)
        sup_ids.append(cur.lastrowid)
    pid = []
    bought = (now - timedelta(days=80)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
    for i, (n, cat, br, cost, price, ro, si, left) in enumerate(prods):
        cur.execute("""INSERT INTO products(name,category,company,quantity,cost_price,selling_price,reorder_level,supplier_id)
                       VALUES(?,?,?,?,?,?,?,?)""", (n, cat, br, 0, cost, price, ro, sup_ids[si]))
        pid.append(cur.lastrowid)
        units = sold[i] + left
        cur.execute("INSERT INTO purchases(supplier_id,purchase_date,total,status) VALUES(?,?,?,?)",
                    (sup_ids[si], bought, units * cost, "Received"))
        cur.execute("INSERT INTO purchase_items(purchase_id,product_id,quantity,unit_cost) VALUES(?,?,?,?)",
                    (cur.lastrowid, pid[i], units, cost))
        cur.execute("UPDATE products SET quantity=quantity+? WHERE id=?", (units, pid[i]))
    cur.execute("INSERT INTO purchases(supplier_id,purchase_date,total,status) VALUES(?,?,?,?)",
                (sup_ids[0], now.isoformat(timespec="seconds"), 20 * 900, "Pending"))
    cur.execute("INSERT INTO purchase_items(purchase_id,product_id,quantity,unit_cost) VALUES(?,?,?,?)",
                (cur.lastrowid, pid[0], 20, 900))
    for when, cust, method, status, lines in sales:
        total = sum(q * p - dsc for _, q, p, _, dsc in lines)
        dtotal = sum(dsc for *_, dsc in lines)
        cur.execute("""INSERT INTO sales(customer_name,sale_date,total,payment_method,payment_status,
                       discount_total,discount_by) VALUES(?,?,?,?,?,?,?)""",
                    (cust, when.isoformat(timespec="seconds"), total, method, status,
                     dtotal, "manager" if dtotal > 0 else None))
        sid = cur.lastrowid
        for i, q, p, pct, dsc in lines:
            cur.execute("""INSERT INTO sale_items(sale_id,product_id,quantity,unit_price,subtotal,
                           discount_percent,discount_amount) VALUES(?,?,?,?,?,?,?)""",
                        (sid, pid[i], q, p, q * p - dsc, pct, dsc))
            cur.execute("UPDATE products SET quantity=quantity-? WHERE id=?", (q, pid[i]))
    con.commit()
    con.close()

# ---------------- LOGIN ----------------
if "user" not in st.session_state:
    st.session_state.user = None
if "role" not in st.session_state:
    st.session_state.role = None

def login_page():
    st.title("📦 Inventory & Warehouse Management System")
    st.subheader("Login")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", type="primary")
    if submitted:
        row = read_df("SELECT username, role FROM users WHERE username=? AND password=?",
                      (username, password))
        if not row.empty:
            st.session_state.user = username
            st.session_state.role = row.iloc[0]["role"]
            st.rerun()
        else:
            st.error("Invalid username or password.")
    st.info("Demo accounts: admin / admin123  |  manager / manager123  |  staff / staff123")

if not st.session_state.user:
    login_page()
    st.stop()

role = st.session_state.role
is_admin = role == "Admin"
can_discount = role in ("Admin", "Manager")

# ---------------- SIDEBAR ----------------
st.sidebar.title("📦 Warehouse System")
st.sidebar.write(f"Signed in: **{st.session_state.user}** ({role})")
pages = ["Dashboard", "Products", "Inventory", "Suppliers", "Purchases", "Sales", "Billing / Invoices", "Reporting & Analytics", "Demand Forecasting", "Alerts & Notifications"]
if is_admin:
    pages.append("User Management")
page = st.sidebar.radio("Navigation", pages)
if st.sidebar.button("Log out"):
    st.session_state.user = None
    st.session_state.role = None
    st.rerun()

# ---------------- DASHBOARD ----------------
if page == "Dashboard":
    st.title("Business Overview")
    products = read_df("SELECT * FROM products")
    sales = read_df("SELECT * FROM sales")
    purchases = read_df("SELECT * FROM purchases")
    low = read_df("SELECT * FROM products WHERE quantity <= reorder_level")
    today = date.today().isoformat()
    today_sales = read_df("SELECT COALESCE(SUM(total),0) AS total FROM sales WHERE date(sale_date)=date(?)", (today,)).iloc[0,0]
    if is_admin and sales.empty and read_df("SELECT COUNT(*) AS c FROM suppliers").iloc[0, 0] == 0:
        st.info("The system is empty. Load demo suppliers, products and 75 days of sales to explore every page.")
        if st.button("📥 Load sample data", type="primary"):
            load_sample_data()
            st.success("Sample data loaded.")
            st.rerun()
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Products", len(products))
    c2.metric("Units in Stock", int(products.quantity.sum()) if not products.empty else 0)
    c3.metric("Today's Sales", money(today_sales))
    c4.metric("Low-stock Products", len(low))
    st.subheader("Recent Sales")
    st.dataframe(read_df("""SELECT s.id AS Sale_ID, s.customer_name AS Customer,
        s.sale_date AS Date, s.total AS Total, s.payment_status AS Payment
        FROM sales s ORDER BY s.id DESC LIMIT 10"""), use_container_width=True)
    st.subheader("Stock Summary")
    if not products.empty:
        st.bar_chart(products.set_index("name")["quantity"])
    else:
        st.info("Add products to start tracking inventory.")
    if not low.empty:
        st.warning("Some products are at or below their reorder level.")
        st.dataframe(low[["id","name","quantity","reorder_level"]], use_container_width=True)

# ---------------- PRODUCTS ----------------
elif page == "Products":
    st.title("Product Management")
    if is_admin:
        with st.expander("➕ Add a product", expanded=True):
            with st.form("add_product"):
                name = st.text_input("Product name")
                category = st.text_input("Category")
                company = st.text_input("Brand / Company")
                a,b,c = st.columns(3)
                qty = a.number_input("Opening quantity", min_value=0, step=1)
                cost = b.number_input("Cost price (Rs.)", min_value=0.0, step=10.0)
                price = c.number_input("Selling price (Rs.)", min_value=0.0, step=10.0)
                reorder = st.number_input("Reorder level", min_value=0, value=5, step=1)
                suppliers = read_df("SELECT id,name FROM suppliers")
                supplier_options = {f'{r["name"]} (ID {r["id"]})': int(r["id"]) for _,r in suppliers.iterrows()}
                supplier_label = st.selectbox("Supplier (optional)", ["None"] + list(supplier_options))
                ok = st.form_submit_button("Save Product")
            if ok:
                if not name.strip():
                    st.error("Product name is required.")
                else:
                    sid = supplier_options.get(supplier_label)
                    execute("""INSERT INTO products(name,category,company,quantity,cost_price,selling_price,reorder_level,supplier_id)
                               VALUES(?,?,?,?,?,?,?,?)""",
                             (name,category,company,int(qty),cost,price,int(reorder),sid))
                    st.success("Product added.")
                    st.rerun()
    st.subheader("Product List")
    st.dataframe(read_df("""SELECT p.id,p.name,p.category,p.company,p.quantity,p.cost_price,p.selling_price,
        p.reorder_level,s.name AS supplier FROM products p LEFT JOIN suppliers s ON p.supplier_id=s.id
        ORDER BY p.name"""), use_container_width=True)
    if is_admin:
        st.subheader("Edit / Delete Product")
        p = read_df("SELECT id,name FROM products")
        if not p.empty:
            chosen = st.selectbox("Select product", p.id.tolist(),
                                  format_func=lambda x: f'{x} - {p.loc[p.id==x,"name"].iloc[0]}')
            current = read_df("SELECT * FROM products WHERE id=?", (int(chosen),)).iloc[0]
            with st.form("edit_product"):
                ename = st.text_input("Name", current["name"])
                ecat = st.text_input("Category", current["category"] or "")
                eqty = st.number_input("Quantity (manual correction)", min_value=0, value=int(current["quantity"]))
                ecost = st.number_input("Cost price", min_value=0.0, value=float(current["cost_price"]))
                eprice = st.number_input("Selling price", min_value=0.0, value=float(current["selling_price"]))
                ereorder = st.number_input("Reorder level", min_value=0, value=int(current["reorder_level"]))
                save = st.form_submit_button("Update Product")
            if save:
                execute("UPDATE products SET name=?,category=?,quantity=?,cost_price=?,selling_price=?,reorder_level=? WHERE id=?",
                        (ename,ecat,int(eqty),ecost,eprice,int(ereorder),int(chosen)))
                st.success("Product updated.")
                st.rerun()
            if st.button("Delete selected product"):
                execute("DELETE FROM products WHERE id=?", (int(chosen),))
                st.warning("Product deleted.")
                st.rerun()

# ---------------- INVENTORY ----------------
elif page == "Inventory":
    st.title("Stock Inventory Tracking")
    inv = read_df("""SELECT p.id,p.name,p.category,p.quantity,p.reorder_level,
        CASE WHEN p.quantity<=p.reorder_level THEN 'REORDER' ELSE 'In Stock' END AS stock_status
        FROM products p ORDER BY p.quantity ASC""")
    st.dataframe(inv, use_container_width=True)
    st.caption("Stock increases when a purchase is marked as received and decreases when a sale is confirmed.")
    if is_admin:
        st.subheader("Manual stock adjustment")
        if not inv.empty:
            pid = st.selectbox("Product ID", inv.id.tolist())
            adjustment = st.number_input("Adjustment (+ to add, - to subtract)", step=1, value=0)
            if st.button("Apply adjustment"):
                current = int(read_df("SELECT quantity FROM products WHERE id=?", (int(pid),)).iloc[0,0])
                if current + adjustment < 0:
                    st.error("Stock cannot become negative.")
                else:
                    execute("UPDATE products SET quantity=quantity+? WHERE id=?", (int(adjustment),int(pid)))
                    st.success("Stock updated.")
                    st.rerun()

# ---------------- SUPPLIERS ----------------
elif page == "Suppliers":
    st.title("Supplier Management")
    if is_admin:
        with st.form("add_supplier"):
            st.subheader("Add Supplier")
            name = st.text_input("Supplier name")
            company = st.text_input("Company")
            phone = st.text_input("Phone")
            email = st.text_input("Email")
            address = st.text_area("Address")
            ok = st.form_submit_button("Add Supplier")
        if ok:
            if name.strip():
                execute("INSERT INTO suppliers(name,company,phone,email,address) VALUES(?,?,?,?,?)",
                        (name,company,phone,email,address))
                st.success("Supplier added.")
                st.rerun()
            else:
                st.error("Supplier name is required.")
    st.dataframe(read_df("SELECT * FROM suppliers ORDER BY name"), use_container_width=True)

# ---------------- PURCHASES ----------------
elif page == "Purchases":
    st.title("Purchase Order Management")
    suppliers = read_df("SELECT id,name FROM suppliers")
    products = read_df("SELECT id,name,cost_price FROM products")
    if is_admin:
        st.subheader("Create Purchase Order")
        if suppliers.empty or products.empty:
            st.info("Add at least one supplier and one product first.")
        else:
            with st.form("purchase_form"):
                s_map = {f'{r["name"]} (ID {r["id"]})': int(r["id"]) for _,r in suppliers.iterrows()}
                supplier_label = st.selectbox("Supplier", list(s_map))
                p_map = {f'{r["name"]} (ID {r["id"]})': int(r["id"]) for _,r in products.iterrows()}
                product_label = st.selectbox("Product", list(p_map))
                quantity = st.number_input("Quantity ordered", min_value=1, value=1, step=1)
                unit_cost = st.number_input("Unit cost (Rs.)", min_value=0.0, step=10.0)
                status = st.selectbox("Order status", ["Pending", "Received"])
                submit = st.form_submit_button("Save Purchase Order")
            if submit:
                pid = p_map[product_label]
                sid = s_map[supplier_label]
                total = quantity * unit_cost
                con = db()
                cur = con.cursor()
                cur.execute("INSERT INTO purchases(supplier_id,purchase_date,total,status) VALUES(?,?,?,?)",
                            (sid,datetime.now().isoformat(timespec="seconds"),total,status))
                purchase_id = cur.lastrowid
                cur.execute("INSERT INTO purchase_items(purchase_id,product_id,quantity,unit_cost) VALUES(?,?,?,?)",
                            (purchase_id,pid,int(quantity),unit_cost))
                if status == "Received":
                    cur.execute("UPDATE products SET quantity=quantity+? WHERE id=?", (int(quantity),pid))
                con.commit()
                con.close()
                st.success(f"Purchase order #{purchase_id} saved.")
                st.rerun()
    st.subheader("Purchase History")
    st.dataframe(read_df("""SELECT pu.id, su.name AS supplier, pu.purchase_date, pu.total, pu.status
        FROM purchases pu LEFT JOIN suppliers su ON pu.supplier_id=su.id ORDER BY pu.id DESC"""),
        use_container_width=True)
    pending = read_df("SELECT id FROM purchases WHERE status='Pending'")
    if is_admin and not pending.empty:
        st.subheader("Receive a pending order")
        purchase_id = st.selectbox("Pending purchase ID", pending.id.tolist())
        if st.button("Mark as Received"):
            con = db()
            cur = con.cursor()
            items = cur.execute("SELECT product_id,quantity FROM purchase_items WHERE purchase_id=?", (int(purchase_id),)).fetchall()
            for product_id, qty in items:
                cur.execute("UPDATE products SET quantity=quantity+? WHERE id=?", (qty,product_id))
            cur.execute("UPDATE purchases SET status='Received' WHERE id=?", (int(purchase_id),))
            con.commit()
            con.close()
            st.success("Order received and stock increased.")
            st.rerun()

# ---------------- SALES ----------------
elif page == "Sales":
    st.title("Sales Management")
    if "cart" not in st.session_state:
        st.session_state.cart = []
    cart = st.session_state.cart
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))

    products = read_df("SELECT id,name,quantity,selling_price FROM products WHERE quantity>0")
    if products.empty:
        st.info("No products are currently available for sale. Add products or receive a purchase first.")
    else:
        st.subheader("1. Add items to the sale")
        if not can_discount:
            st.caption("Discounts can only be applied by a Manager or Admin.")
        pmap = {f'{r["name"]} (Available: {r["quantity"]})': int(r["id"]) for _,r in products.iterrows()}
        plabel = st.selectbox("Product", list(pmap))
        pid = pmap[plabel]
        selected = products[products.id == pid].iloc[0]
        in_cart = sum(i["qty"] for i in cart if i["product_id"] == pid)
        available = int(selected["quantity"]) - in_cart
        if available <= 0:
            st.warning("All available stock of this product is already in the sale.")
        else:
            a, b = st.columns(2)
            qty = a.number_input("Quantity", min_value=1, max_value=available, value=1, step=1)
            unit_price = b.number_input("Unit selling price (Rs.)", min_value=0.0,
                                        value=float(selected["selling_price"]), step=10.0)
            gross = qty * unit_price
            disc_type, disc_val = "No discount", 0.0
            if can_discount:
                c, d = st.columns(2)
                disc_type = c.selectbox("Discount on this item",
                                        ["No discount", "Percentage (%)", "Fixed amount (Rs.)"])
                if disc_type == "Percentage (%)":
                    disc_val = d.number_input("Discount %", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
                elif disc_type == "Fixed amount (Rs.)":
                    disc_val = d.number_input("Discount amount (Rs., whole line)", min_value=0.0,
                                              max_value=float(gross), value=0.0, step=10.0)
            if disc_type == "Percentage (%)":
                disc_pct, disc_amt = disc_val, round(gross * disc_val / 100, 2)
            elif disc_type == "Fixed amount (Rs.)":
                disc_pct, disc_amt = 0.0, round(disc_val, 2)
            else:
                disc_pct, disc_amt = 0.0, 0.0
            net = gross - disc_amt
            st.write(f"Line: {money(gross)} - discount {money(disc_amt)} = **{money(net)}**")
            if st.button("➕ Add to sale"):
                cart.append({"product_id": pid, "name": selected["name"], "qty": int(qty),
                             "unit_price": float(unit_price), "disc_pct": float(disc_pct),
                             "disc_amt": float(disc_amt)})
                st.rerun()

        st.subheader("2. Current sale")
        if not cart:
            st.info("No items added yet.")
        else:
            view = pd.DataFrame([{
                "#": n + 1, "Product": i["name"], "Qty": i["qty"], "Unit Price": i["unit_price"],
                "Gross": i["qty"] * i["unit_price"],
                "Discount %": i["disc_pct"] if i["disc_pct"] else None,
                "Discount (Rs.)": i["disc_amt"],
                "Line Total": i["qty"] * i["unit_price"] - i["disc_amt"],
            } for n, i in enumerate(cart)])
            st.dataframe(view, use_container_width=True, hide_index=True)
            subtotal = sum(i["qty"] * i["unit_price"] for i in cart)
            total_disc = sum(i["disc_amt"] for i in cart)
            grand = subtotal - total_disc
            m1, m2, m3 = st.columns(3)
            m1.metric("Subtotal", money(subtotal))
            m2.metric("Total discount", money(total_disc))
            m3.metric("Grand total", money(grand))

            r1, r2 = st.columns([3, 1])
            remove_n = r1.selectbox("Remove item #", list(range(1, len(cart) + 1)))
            if r2.button("Remove"):
                cart.pop(remove_n - 1)
                st.rerun()

            st.subheader("3. Confirm sale")
            customer = st.text_input("Customer name")
            e, f = st.columns(2)
            payment = e.selectbox("Payment method", ["Cash", "Card", "Bank Transfer", "Other"])
            status = f.selectbox("Payment status", ["Paid", "Unpaid", "Partially Paid"])
            g1, g2 = st.columns(2)
            if g1.button("Confirm Sale", type="primary"):
                con = db()
                cur = con.cursor()
                try:
                    # Re-check stock and re-validate discounts against the database at save time.
                    needed = {}
                    for i in cart:
                        needed[i["product_id"]] = needed.get(i["product_id"], 0) + i["qty"]
                    problem = None
                    for p_id, need in needed.items():
                        row = cur.execute("SELECT name,quantity FROM products WHERE id=?", (p_id,)).fetchone()
                        if not row or row[1] < need:
                            problem = f"Insufficient stock for {row[0] if row else p_id}. Sale was not saved."
                            break
                    for i in cart:
                        if not can_discount and i["disc_amt"] > 0:
                            problem = "Only a Manager or Admin can apply discounts."
                        if i["disc_amt"] > i["qty"] * i["unit_price"] + 0.001:
                            problem = "A discount is larger than its line total."
                    if problem:
                        con.close()
                        st.error(problem)
                    else:
                        cur.execute("""INSERT INTO sales(customer_name,sale_date,total,payment_method,
                                       payment_status,discount_total,discount_by) VALUES(?,?,?,?,?,?,?)""",
                                    (customer.strip() or "Walk-in Customer",
                                     datetime.now().isoformat(timespec="seconds"),
                                     grand, payment, status, total_disc,
                                     st.session_state.user if total_disc > 0 else None))
                        sale_id = cur.lastrowid
                        for i in cart:
                            line_net = i["qty"] * i["unit_price"] - i["disc_amt"]
                            cur.execute("""INSERT INTO sale_items(sale_id,product_id,quantity,unit_price,subtotal,
                                           discount_percent,discount_amount) VALUES(?,?,?,?,?,?,?)""",
                                        (sale_id, i["product_id"], i["qty"], i["unit_price"], line_net,
                                         i["disc_pct"], i["disc_amt"]))
                            cur.execute("UPDATE products SET quantity=quantity-? WHERE id=?",
                                        (i["qty"], i["product_id"]))
                        con.commit()
                        con.close()
                        st.session_state.cart = []
                        st.session_state.last_sale_id = sale_id
                        st.session_state.flash = f"Sale #{sale_id} saved ({money(grand)}). Stock has been updated."
                        st.rerun()
                except sqlite3.Error as ex:
                    con.rollback()
                    con.close()
                    st.error(f"Could not save sale: {ex}")
            if g2.button("Clear sale"):
                st.session_state.cart = []
                st.rerun()

    st.subheader("Sales History")
    st.dataframe(read_df("""SELECT s.id AS Sale_ID,s.customer_name AS Customer,s.sale_date AS Date,
        s.total AS Total,s.discount_total AS Discount,s.discount_by AS Discount_By,
        s.payment_method AS Method,s.payment_status AS Status
        FROM sales s ORDER BY s.id DESC"""), use_container_width=True)

# ---------------- BILLING ----------------
elif page == "Billing / Invoices":
    st.title("Order Processing & Billing")
    sales = read_df("SELECT id,customer_name,total,sale_date FROM sales ORDER BY id DESC")
    if sales.empty:
        st.info("No sales have been recorded yet.")
    else:
        sale_id = st.selectbox("Select sale / invoice", sales.id.tolist(),
                               format_func=lambda x: f'INV-{x:05d} | {sales.loc[sales.id==x,"customer_name"].iloc[0]}')
        sale = read_df("SELECT * FROM sales WHERE id=?", (int(sale_id),)).iloc[0]
        items = read_df("""SELECT p.name AS Product,si.quantity AS Quantity,si.unit_price AS Unit_Price,
            si.unit_price*si.quantity AS Gross,si.discount_percent AS Discount_Pct,
            si.discount_amount AS Discount,si.subtotal AS Line_Total FROM sale_items si JOIN products p ON p.id=si.product_id WHERE si.sale_id=?""",
                        (int(sale_id),))
        st.markdown(f"### Invoice INV-{int(sale_id):05d}")
        st.write("**Customer:**", sale["customer_name"])
        st.write("**Date:**", sale["sale_date"])
        st.dataframe(items, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.metric("Total Discount", money(sale["discount_total"]))
        d2.metric("Invoice Total", money(sale["total"]))
        if sale["discount_by"]:
            st.caption(f"Discount approved by: {sale['discount_by']}")
        st.write("Payment:", sale["payment_method"], "|", sale["payment_status"])
        st.download_button("Download invoice data (CSV)", items.to_csv(index=False).encode("utf-8"),
                           file_name=f"invoice_{sale_id}.csv", mime="text/csv")

# ---------------- ANALYTICS ----------------
elif page == "Reporting & Analytics":
    st.title("Reporting & Analytics")
    sales = read_df("SELECT * FROM sales")
    if sales.empty:
        st.info("Record sales to see analytics.")
    else:
        sales["sale_date"] = pd.to_datetime(sales["sale_date"])
        c1,c2,c3 = st.columns(3)
        c1.metric("Total Sales Revenue", money(sales.total.sum()))
        c2.metric("Number of Transactions", len(sales))
        c3.metric("Average Sale Value", money(sales.total.mean()))
        daily = sales.set_index("sale_date").resample("D")["total"].sum()
        st.subheader("Daily Sales Trend")
        st.line_chart(daily)
        top = read_df("""SELECT p.name AS Product,SUM(si.quantity) AS Units_Sold,
                         SUM(si.subtotal) AS Sales_Value
                         FROM sale_items si JOIN products p ON p.id=si.product_id
                         GROUP BY p.id ORDER BY Units_Sold DESC""")
        st.subheader("Top-selling Products")
        st.dataframe(top, use_container_width=True)
        if not top.empty:
            st.bar_chart(top.set_index("Product")["Units_Sold"])

# ---------------- FORECASTING ----------------
elif page == "Demand Forecasting":
    st.title("Demand Forecasting")
    st.caption("Predicts daily demand from your sales history (smoothed recent sales + trend + weekday pattern), "
               "then works out when each product will run out and how much to order.")
    wide = sales_history()
    prods = read_df("SELECT id,name,quantity FROM products ORDER BY name")
    if wide is None or prods.empty:
        st.info("No sales history yet. Record some sales (or load the sample data from the Dashboard), then forecasts will appear here.")
    else:
        st.caption(f"Based on {len(wide)} days of sales history. More history = better forecasts.")
        c1, c2 = st.columns(2)
        horizon = c1.radio("Forecast period", [7, 14, 30], index=2, horizontal=True, format_func=lambda x: f"Next {x} days")
        lead = c2.slider("Supplier delivery time (days)", 1, 30, 7)
        plan = stock_plan(prods, wide, horizon, lead)

        m1, m2, m3 = st.columns(3)
        m1.metric("🔴 Order now", int((plan["_rank"] == 0).sum()))
        m2.metric("🟠 Order soon", int((plan["_rank"] == 1).sum()))
        m3.metric("🟢 OK", int((plan["_rank"] == 2).sum()))

        acc = overall_accuracy(wide, [int(x) for x in prods["id"]])
        if acc:
            st.caption(f"Accuracy check (weekly demand, past weeks, all products): this forecast is off by {acc[0]*100:.0f}% "
                       f"vs {acc[1]*100:.0f}% for a plain 7-day average. Items that sell only a few units a week are naturally hard to predict.")

        st.subheader("Stock plan for all products")
        st.dataframe(plan[PLAN_COLS], use_container_width=True, hide_index=True)
        st.download_button("Download stock plan (CSV)", plan[PLAN_COLS].to_csv(index=False).encode("utf-8"),
                           file_name="stock_plan.csv", mime="text/csv")
        st.caption(f"Status: Order now = stock runs out before a delivery could arrive ({lead} days). "
                   f"Order soon = runs out within {lead + 7} days. Suggested order covers the next {horizon} days plus delivery time.")

        st.subheader("Product forecast")
        sellers = plan[plan["Status"] != "No recent sales"]
        if sellers.empty:
            st.info("No product has sold in the last 30 days.")
        else:
            chosen = st.selectbox("Select product", sellers["id"].tolist(),
                                  format_func=lambda x: sellers.loc[sellers.id == x, "Product"].iloc[0])
            row = sellers[sellers.id == chosen].iloc[0]
            series = wide[int(chosen)]
            fc = fit_forecast(series, horizon)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"Expected sales, next {horizon} days", f"{fc.sum():.0f} units")
            k2.metric("Days of stock left", row["Days left"])
            k3.metric("Runs out on", row["Runs out on"])
            k4.metric("Suggested order", f"{int(row['Suggested order'])} units")
            chart = pd.DataFrame({"Actual sales": series.tail(30), "Forecast": fc})
            st.line_chart(chart)
            bt = backtest(series)
            if bt is None:
                st.caption("Accuracy check needs at least 3 weeks of history with recent sales.")
            else:
                model_err, base_err = bt
                st.write(f"**Accuracy check:** hiding each of the past weeks and predicting its total, this forecast is off by "
                         f"**{model_err*100:.0f}%** on average, versus **{base_err*100:.0f}%** for a plain 7-day average.")
                if model_err <= base_err:
                    st.success("The forecast model beats the simple average for this product.")
                else:
                    st.caption("For this product the simple average did slightly better; sales are very irregular. Treat the forecast as a rough guide.")

# ---------------- ALERTS ----------------
elif page == "Alerts & Notifications":
    st.title("Alerts & Notifications")
    low = read_df("SELECT id,name,quantity,reorder_level FROM products WHERE quantity<=reorder_level ORDER BY quantity")
    if low.empty:
        st.success("No low-stock alerts. All products are above their reorder levels.")
    else:
        st.warning(f"{len(low)} product(s) need attention.")
        st.dataframe(low, use_container_width=True)
        st.write("Restock suggestions are based on the reorder levels set for each product.")
    st.subheader("Forecast-based alerts")
    lead = st.slider("Supplier delivery time (days)", 1, 30, 7, key="alert_lead")
    wide = sales_history()
    allp = read_df("SELECT id,name,quantity FROM products")
    if wide is None or allp.empty:
        st.info("Forecast alerts appear once there is sales history.")
    else:
        plan = stock_plan(allp, wide, 14, lead)
        urgent = plan[plan["_rank"] <= 1]
        if urgent.empty:
            st.success("No product is predicted to run out soon.")
        else:
            for _, r in urgent.iterrows():
                msg = (f"**{r['Product']}** - {r['Status']}: {r['Stock']} in stock, about {r['Days left']} day(s) left "
                       f"(runs out {r['Runs out on']}). Suggested order: {r['Suggested order']} units.")
                (st.error if r["_rank"] == 0 else st.warning)(msg)

# ---------------- USERS ----------------
elif page == "User Management":
    st.title("User Authentication & Role Management")
    if not is_admin:
        st.error("Admin access required.")
    else:
        with st.form("new_user"):
            username = st.text_input("New username")
            password = st.text_input("Temporary password", type="password")
            new_role = st.selectbox("Role", ["Admin","Manager","Staff"])
            submit = st.form_submit_button("Create user")
        if submit:
            try:
                if username.strip() and password:
                    execute("INSERT INTO users(username,password,role) VALUES(?,?,?)",
                            (username,password,new_role))
                    st.success("User created.")
                    st.rerun()
                else:
                    st.error("Enter username and password.")
            except sqlite3.IntegrityError:
                st.error("That username already exists.")
        st.dataframe(read_df("SELECT id,username,role FROM users"), use_container_width=True)

st.sidebar.caption("Student project starter • SQLite database")
