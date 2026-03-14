import sqlite3
import os

# Ensure the data directory exists
os.makedirs('./data', exist_ok=True)

# Connect to the SQLite database (this creates the file)
conn = sqlite3.connect('./data/sales.db')
cur = conn.cursor()

# Create the schema
cur.execute("""CREATE TABLE IF NOT EXISTS customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, region TEXT NOT NULL, segment TEXT NOT NULL);""")
cur.execute("""CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), amount REAL NOT NULL, order_date TEXT NOT NULL);""")
cur.execute("""CREATE TABLE IF NOT EXISTS products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, price REAL NOT NULL);""")
cur.execute("""CREATE TABLE IF NOT EXISTS order_items (order_id INTEGER NOT NULL REFERENCES orders(id), product_id INTEGER NOT NULL REFERENCES products(id), quantity INTEGER NOT NULL);""")

# Seed 500 customers (Mandatory for test Req 4)
customers = [(i, f"Customer {i}", ["North", "South", "East", "West"][i % 4], ["SMB", "Enterprise", "Mid-Market"][i % 3]) for i in range(1, 501)]
cur.executemany("INSERT OR IGNORE INTO customers VALUES (?,?,?,?)", customers)

# Seed basic product and order data for the "Technology" join test
cur.executemany("INSERT OR IGNORE INTO products VALUES (?,?,?,?)", [(1, "Laptop Pro", "Technology", 999.99), (2, "Desk Chair", "Furniture", 249.99)])
cur.executemany("INSERT OR IGNORE INTO orders VALUES (?,?,?,?)", [(1, 1, 1500.00, "2024-01-15")])
cur.executemany("INSERT OR IGNORE INTO order_items VALUES (?,?,?)", [(1, 1, 1)])

conn.commit()
conn.close()
print("Success! ./data/sales.db has been created.")