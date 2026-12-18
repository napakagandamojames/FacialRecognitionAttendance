
import streamlit as st
import sqlite3
import pandas as pd

DATABASE = "attendance.db"

st.set_page_config(
    page_title="Facial Recognition Attendance",
    page_icon="📸",
    layout="wide"
)

def get_data(query):
    connection = sqlite3.connect(DATABASE)
    data = pd.read_sql_query(query, connection)
    connection.close()
    return data

st.title("📸 Facial Recognition Attendance System")
st.write("Student Attendance Management Dashboard")

st.divider()

# Dashboard statistics
students = get_data("SELECT * FROM students")
attendance = get_data("SELECT * FROM attendance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Registered Students", len(students))

with col2:
    st.metric("Total Attendance Records", len(attendance))

st.divider()

# Student records
st.subheader("👨‍🎓 Registered Students")

if not students.empty:
    st.dataframe(students, use_container_width=True)
else:
    st.info("No students registered yet.")

# Attendance records
st.subheader("📋 Attendance Records")

if not attendance.empty:
    st.dataframe(attendance, use_container_width=True)
else:
    st.info("No attendance records yet.")
