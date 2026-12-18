
import sqlite3

DATABASE = "attendance.db"


def connect_db():
    return sqlite3.connect(DATABASE)


def create_tables():
    connection = connect_db()
    cursor = connection.cursor()

    # Student information table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    # Attendance records table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            attendance_date TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (student_id)
                REFERENCES students(student_id)
        )
    """)

    connection.commit()
    connection.close()

    print("Database and tables created successfully!")


if __name__ == "__main__":
    create_tables()
