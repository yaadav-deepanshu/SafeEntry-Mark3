import sqlite3

DB_FILE = "plates.db"

def read_plates():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM plates ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    if rows:
        print("ID | Plate Number | Timestamp")
        print("-" * 40)
        for row in rows:
            print(f"{row[0]} | {row[1]} | {row[2]}")
    else:
        print("No records found in the database.")

if __name__ == "__main__":
    read_plates()
