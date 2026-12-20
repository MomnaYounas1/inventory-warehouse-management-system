"""
Fills inventory.db with realistic sample data (suppliers, products, purchases,
30 days of sales with discounts). Run from the project folder AFTER you have
started the app at least once:

    venv\\Scripts\\python seed_data.py

Safe to run once. It refuses to run twice (so you don't get duplicates).
"""
import sqlite3, random, os, sys
from datetime import datetime, timedelta

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inventory.db")
con = sqlite3.connect(DB)
cur = con.cursor()

def add_col(table, col, ddl):
    cols = [r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()]
    if col not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
add_col("sale_items", "discount_percent", "REAL NOT NULL DEFAULT 0")
add_col("sale_items", "discount_amount", "REAL NOT NULL DEFAULT 0")
add_col("sales", "discount_total", "REAL NOT NULL DEFAULT 0")
add_col("sales", "discount_by", "TEXT")

if cur.execute("SELECT COUNT(*) FROM suppliers").fetchone()[0] > 0:
    print("Suppliers already exist - sample data was probably loaded already. Nothing changed.")
    sys.exit()

random.seed(7)

suppliers = [
    ("Ali Raza", "TechWorld Distributors", "0300-1234567", "ali@techworld.pk", "Hall Road, Lahore"),
    ("Sana Malik", "Office Mart Pvt Ltd", "0321-7654321", "sana@officemart.pk", "Saddar, Karachi"),
    ("Usman Tariq", "Digital Hub Traders", "0333-1112223", "usman@digitalhub.pk", "Blue Area, Islamabad"),
    ("Hira Fatima", "Home & Living Supplies", "0345-9998887", "hira@homeliving.pk", "Gulberg, Lahore"),
]
sup_ids = []
for s in suppliers:
    cur.execute("INSERT INTO suppliers(name,company,phone,email,address) VALUES(?,?,?,?,?)", s)
    sup_ids.append(cur.lastrowid)

# name, category, brand, cost, price, reorder, supplier index, units bought
products = [
    ("Wireless Mouse", "Accessories", "Logitech", 900, 1400, 10, 0, 60),
    ("Mechanical Keyboard", "Accessories", "Redragon", 4500, 6500, 8, 0, 25),
    ("USB-C Charger 65W", "Accessories", "Anker", 2200, 3200, 10, 0, 40),
    ("27-inch Monitor", "Electronics", "Dell", 28000, 36000, 4, 2, 12),
    ("Laptop Bag", "Accessories", "Targus", 1800, 2800, 6, 2, 30),
    ("Webcam HD 1080p", "Electronics", "Logitech", 5500, 7800, 5, 2, 15),
    ("A4 Paper Ream", "Stationery", "PaperOne", 950, 1250, 20, 1, 120),
    ("Ballpoint Pens (Box of 50)", "Stationery", "Dollar", 450, 700, 15, 1, 80),
    ("Stapler Heavy Duty", "Stationery", "Kangaro", 600, 950, 8, 1, 35),
    ("Office Chair", "Furniture", "Interwood", 11000, 15500, 3, 3, 10),
    ("LED Desk Lamp", "Home", "Philips", 1600, 2400, 6, 3, 28),
    ("External Hard Drive 1TB", "Electronics", "Seagate", 9500, 12500, 5, 2, 18),
]
pid = []
for n, cat, br, cost, price, ro, si, units in products:
    cur.execute("""INSERT INTO products(name,category,company,quantity,cost_price,selling_price,reorder_level,supplier_id)
                   VALUES(?,?,?,?,?,?,?,?)""", (n, cat, br, 0, cost, price, ro, sup_ids[si]))
    pid.append(cur.lastrowid)

now = datetime.now()

# One received purchase order per product, ~35 days ago
for i, (n, cat, br, cost, price, ro, si, units) in enumerate(products):
    when = (now - timedelta(days=35)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
    cur.execute("INSERT INTO purchases(supplier_id,purchase_date,total,status) VALUES(?,?,?,?)",
                (sup_ids[si], when, units * cost, "Received"))
    pu = cur.lastrowid
    cur.execute("INSERT INTO purchase_items(purchase_id,product_id,quantity,unit_cost) VALUES(?,?,?,?)",
                (pu, pid[i], units, cost))
    cur.execute("UPDATE products SET quantity=quantity+? WHERE id=?", (units, pid[i]))
# One pending order so you can test "Mark as Received"
cur.execute("INSERT INTO purchases(supplier_id,purchase_date,total,status) VALUES(?,?,?,?)",
            (sup_ids[0], now.isoformat(timespec="seconds"), 20 * 900, "Pending"))
pu = cur.lastrowid
cur.execute("INSERT INTO purchase_items(purchase_id,product_id,quantity,unit_cost) VALUES(?,?,?,?)", (pu, pid[0], 20, 900))

customers = ["Walk-in Customer", "Ahmed Khan", "Bilal Traders", "City School", "Zainab Stores",
             "Noor Enterprises", "Kamran Ali", "Fatima Office Solutions", "Green Valley Academy"]
methods = ["Cash", "Card", "Bank Transfer"]
# popular items sell more often
weights = [10, 5, 7, 2, 5, 3, 12, 9, 6, 1, 5, 3]

for d in range(30, -1, -1):
    day = now - timedelta(days=d)
    for _ in range(random.randint(0, 3)):
        stock = {r[0]: r[1] for r in cur.execute("SELECT id,quantity FROM products")}
        lines, used = [], set()
        for _ in range(random.randint(1, 3)):
            i = random.choices(range(len(products)), weights)[0]
            if i in used or stock[pid[i]] <= 0:
                continue
            used.add(i)
            qty = min(random.randint(1, 4), stock[pid[i]])
            price = products[i][4]
            gross = qty * price
            r = random.random()          # ~35% of lines get a manager discount
            if r < 0.20:
                pct = random.choice([5, 10, 15]); disc = round(gross * pct / 100, 2)
            elif r < 0.35:
                pct = 0; disc = float(random.choice([100, 200, 500]))
            else:
                pct = 0; disc = 0.0
            lines.append((pid[i], qty, price, pct, min(disc, gross)))
        if not lines:
            continue
        total = sum(q * p - dsc for _, q, p, _, dsc in lines)
        dtotal = sum(dsc for *_, dsc in lines)
        when = day.replace(hour=random.randint(10, 19), minute=random.randint(0, 59), second=0, microsecond=0)
        cur.execute("""INSERT INTO sales(customer_name,sale_date,total,payment_method,payment_status,
                       discount_total,discount_by) VALUES(?,?,?,?,?,?,?)""",
                    (random.choice(customers), when.isoformat(timespec="seconds"), total,
                     random.choice(methods), random.choices(["Paid", "Unpaid", "Partially Paid"], [8, 1, 1])[0],
                     dtotal, "manager" if dtotal > 0 else None))
        sid = cur.lastrowid
        for p_id, q, p, pct, dsc in lines:
            cur.execute("""INSERT INTO sale_items(sale_id,product_id,quantity,unit_price,subtotal,
                           discount_percent,discount_amount) VALUES(?,?,?,?,?,?,?)""",
                        (sid, p_id, q, p, q * p - dsc, pct, dsc))
            cur.execute("UPDATE products SET quantity=quantity-? WHERE id=?", (q, p_id))

con.commit()
for t in ["suppliers", "products", "purchases", "sales", "sale_items"]:
    print(f"{t:15s}", cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
print("Low-stock products:", cur.execute("SELECT COUNT(*) FROM products WHERE quantity<=reorder_level").fetchone()[0])
con.close()
print("Done. Refresh the app in your browser.")
