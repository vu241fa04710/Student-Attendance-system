"""
db.py
------
Central MongoDB connection handler for the whole project.

Every other script imports `get_database()` from here instead of
connecting separately — this way the connection string only needs to be
set in ONE place.

You can configure the connection in two ways:

  1. Environment variable (recommended):
        set MONGO_URI=mongodb://localhost:27017/          (Windows PowerShell: $env:MONGO_URI="...")
        export MONGO_URI="mongodb://localhost:27017/"     (Mac/Linux)

  2. Or just hardcode it below by editing MONGO_URI directly.

For MongoDB Atlas (cloud), MONGO_URI looks like:
    mongodb+srv://<username>:<password>@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
"""

import os
import sys
from pymongo import MongoClient
from pymongo.errors import ServerSelectionTimeoutError

# ---- CONFIGURE YOUR CONNECTION HERE ----
# Default assumes a local MongoDB Community Server running on the default port.
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")

DB_NAME = "attendance_system"

_client = None


def get_client():
    """Return a cached MongoClient, creating it on first use."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _client


def get_database():
    """Return the attendance_system database handle."""
    return get_client()[DB_NAME]


def test_connection():
    """Ping the server to confirm the connection actually works."""
    try:
        get_client().admin.command("ping")
        print(f"[OK] Connected to MongoDB successfully.")
        print(f"      URI: {MONGO_URI}")
        print(f"      Database: {DB_NAME}")
        return True
    except ServerSelectionTimeoutError as e:
        print("[ERROR] Could not connect to MongoDB.")
        print(f"        URI tried: {MONGO_URI}")
        print(f"        Details: {e}")
        print("\nCheck that:")
        print("  1. MongoDB is installed and the mongod service is running (local setup), OR")
        print("  2. Your MONGO_URI is correct and your Atlas cluster's IP Access List includes your IP (cloud setup).")
        return False


if __name__ == "__main__":
    # Run this file directly to sanity-check your connection:
    #   python db.py
    ok = test_connection()
    sys.exit(0 if ok else 1)
