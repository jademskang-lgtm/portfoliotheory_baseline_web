import sqlite3
import pandas as pd
from datetime import datetime

class DatabaseManager:
    def __init__(self, db_path="portfolio_data.db"):
        self.db_path = db_path
        self._initialize_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _initialize_db(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prices (
                date TEXT,
                ticker TEXT,
                price REAL,
                PRIMARY KEY (date, ticker)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_date ON prices (date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_ticker ON prices (ticker)")
        
        # Pre-calculation results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS precalc_results (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TEXT
            )
        """)
        conn.commit()
        conn.close()

    def get_last_date(self, ticker):
        """Returns the last available date for a specific ticker as a datetime.date object."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(date) FROM prices WHERE ticker = ?", (ticker,))
        result = cursor.fetchone()
        conn.close()
        
        if result and result[0]:
            return datetime.strptime(result[0], "%Y-%m-%d").date()
        return None

    def get_first_date(self, ticker):
        """Returns the earliest available date for a specific ticker as a datetime.date object."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT MIN(date) FROM prices WHERE ticker = ?", (ticker,))
        result = cursor.fetchone()
        conn.close()
        
        if result and result[0]:
            return datetime.strptime(result[0], "%Y-%m-%d").date()
        return None

    def save_price_data(self, ticker, series):
        """
        Saves a pandas Series (index=Date, values=Price) to the DB.
        Uses INSERT OR REPLACE to handle upserts.
        """
        if series.empty:
            return

        conn = self._get_connection()
        # Convert Series to list of tuples (date, ticker, price)
        data = []
        for date, price in series.items():
            date_str = date.strftime("%Y-%m-%d")
            # Handle potential NaNs or infs
            price_val = float(price) if pd.notna(price) else None
            if price_val is not None:
                data.append((date_str, ticker, price_val))
            
        if not data:
            conn.close()
            return

        # Bulk upsert (replace)
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO prices (date, ticker, price) VALUES (?, ?, ?)",
                data
            )
        conn.close()

    def load_price_data(self, tickers, start_date, end_date):
        """
        Loads data for multiple tickers within a date range.
        Returns a DataFrame with index=Date and columns=Ticker.
        Dates are aligned to the union of available data, but here we return raw data.
        """
        if not tickers:
            return pd.DataFrame()

        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        
        placeholders = ','.join(['?'] * len(tickers))
        query = f"""
            SELECT date, ticker, price 
            FROM prices 
            WHERE ticker IN ({placeholders}) 
            AND date >= ? AND date <= ?
            ORDER BY date
        """
        
        conn = self._get_connection()
        try:
            params = tickers + [start_str, end_str]
            df = pd.read_sql_query(query, conn, params=params)
        except Exception:
            conn.close()
            return pd.DataFrame()
        conn.close()

        if df.empty:
            return pd.DataFrame()

        # Convert date column to datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Pivot: Index=date, Columns=ticker, Values=price
        # Using pivot_table to handle potential duplicates (though distinct PK prevents it)
        df_pivoted = df.pivot(index='date', columns='ticker', values='price')
        
        return df_pivoted

    def save_precalc(self, key, data_json):
        """Saves a JSON string to the precalc_results table."""
        conn = self._get_connection()
        updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO precalc_results (key, value, updated_at) VALUES (?, ?, ?)",
                (key, data_json, updated_at)
            )
        conn.close()

    def load_precalc(self, key):
        """Loads a JSON string from the precalc_results table."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM precalc_results WHERE key = ?", (key,))
        result = cursor.fetchone()
        conn.close()
        
        if result and result[0]:
            return result[0]
        return None
