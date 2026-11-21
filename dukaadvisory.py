"""
Duka Stock Advisor (scikit-learn version)

A session-based tool for small shops (dukas). The shopkeeper reports daily
sales and remaining stock. The tool tracks each item, warns when one is
running low, and prints a restock list ranked by priority.

The machine learning part: for each item, a LinearRegression model is trained
on its own sales history (day number -> units sold). The model learns the
trend (sales rising or falling), predicts future daily sales, and we use those
predictions to work out how many DAYS OF STOCK ARE LEFT.

With too little data (fewer than MIN_DAYS_FOR_ML days) a regression line is not
trustworthy, so the tool falls back to a simple moving average.

Install:  pip install scikit-learn numpy
Run:      python duka_stock_advisor_ml.py
"""

import json
import os

import numpy as np
from sklearn.linear_model import LinearRegression

DATA_FILE = "duka_data.json"

WINDOW = 7              # days used by the moving-average fallback
MIN_DAYS_FOR_ML = 4     # need at least this many days to train the model
MAX_HORIZON = 30        # look at most this many days ahead
URGENT_DAYS = 1         # <= this many days of stock left -> URGENT
SOON_DAYS = 3           # <= this many days of stock left -> SOON


# 
# Item: holds the data and the forecasting logic for a single product
# 
class Item:
    def __init__(self, name, stock, threshold, sales=None):
        self.name = name
        self.stock = stock            # units currently on the shelf
        self.threshold = threshold    # fixed low-stock level (baseline rule)
        self.sales = sales or []      # units sold each day, oldest first

    def record_day(self, sold, stock_left):
        """Store one day's sales and the new stock level."""
        self.sales.append(sold)
        self.stock = stock_left

    # forecasting
    def uses_ml(self):
        return len(self.sales) >= MIN_DAYS_FOR_ML

    def avg_daily_sales(self):
        """Moving average over the last WINDOW days (also the fallback)."""
        recent = self.sales[-WINDOW:]
        return sum(recent) / len(recent) if recent else 0.0

    def forecast_sales(self, days_ahead):
        """
        Predict units sold on each of the next `days_ahead` days.
        Returns a numpy array with one prediction per future day.
        """
        n = len(self.sales)
        if not self.uses_ml():
            return np.full(days_ahead, self.avg_daily_sales())

        # X = day numbers as a column (scikit-learn wants 2D input)
        # y = units sold on those days
        X = np.arange(n).reshape(-1, 1)
        y = np.array(self.sales)

        model = LinearRegression()
        model.fit(X, y)

        future_days = np.arange(n, n + days_ahead).reshape(-1, 1)
        predictions = model.predict(future_days)

        # Sales cannot be negative, even if the trend line dips below zero
        return np.clip(predictions, 0, None)

    def days_left(self):
        """
        Walk forward day by day, subtracting predicted sales from stock,
        and return how many days until the stock hits zero.
        """
        if self.stock <= 0:
            return 0.0

        predicted = self.forecast_sales(MAX_HORIZON)
        remaining = float(self.stock)
        for day, units in enumerate(predicted):
            if units >= remaining:
                # Stock runs out part-way through this day
                return day + (remaining / units if units > 0 else 0)
            remaining -= units
        return float("inf")   # lasts beyond the forecast horizon

    #  rules 
    def is_low(self):
        """Baseline rule: stock at or below the fixed threshold."""
        return self.stock <= self.threshold

    def priority(self):
        """Return 'URGENT', 'SOON', or None (no action needed)."""
        days = self.days_left()
        if self.stock <= 0 or days <= URGENT_DAYS:
            return "URGENT"
        if days <= SOON_DAYS or self.is_low():
            return "SOON"
        return None

    def trend_label(self):
        """Describe the sales trend so the shopkeeper can read it."""
        if not self.uses_ml():
            return "n/a"
        X = np.arange(len(self.sales)).reshape(-1, 1)
        slope = LinearRegression().fit(X, np.array(self.sales)).coef_[0]
        if slope > 0.3:
            return "rising"
        if slope < -0.3:
            return "falling"
        return "steady"

    def to_dict(self):
        return {"name": self.name, "stock": self.stock,
                "threshold": self.threshold, "sales": self.sales}


# 
# Saving and loading, so data survives between sessions
# 
def save_inventory(inventory):
    with open(DATA_FILE, "w") as f:
        json.dump([item.to_dict() for item in inventory.values()], f, indent=2)


def load_inventory():
    if not os.path.exists(DATA_FILE):
        return {}
    try:
        with open(DATA_FILE) as f:
            rows = json.load(f)
        return {r["name"].lower(): Item(r["name"], r["stock"],
                                        r["threshold"], r["sales"])
                for r in rows}
    except (json.JSONDecodeError, KeyError):
        print("Warning: saved data was unreadable. Starting fresh.")
        return {}


# 
# Input helpers (validation so a typo does not crash the session)
# 
def ask_int(prompt, allow_blank=False):
    """Ask for a whole number >= 0. Blank returns None if allowed."""
    while True:
        text = input(prompt).strip()
        if allow_blank and text == "":
            return None
        try:
            value = int(text)
            if value < 0:
                print("  Please enter 0 or more.")
                continue
            return value
        except ValueError:
            print("  Please enter a whole number, e.g. 12.")


def ask_text(prompt):
    while True:
        text = input(prompt).strip()
        if text:
            return text
        print("  This cannot be empty.")


def days_text(days):
    return "-" if days == float("inf") else f"{days:.1f}"


# 
# Menu actions
# 
def add_item(inventory):
    name = ask_text("Item name (e.g. sugar 1kg): ")
    key = name.lower()
    if key in inventory:
        print(f"  '{name}' already exists.")
        return
    stock = ask_int("  Current stock (units): ")
    threshold = ask_int("  Warn me when stock falls to (units): ")
    inventory[key] = Item(name, stock, threshold)
    print(f"  Added {name}.")


def record_sales(inventory):
    if not inventory:
        print("  No items yet. Add some first.")
        return
    print("\nEnter today's figures. Press Enter on 'sold' to skip an item.")
    for item in inventory.values():
        print(f"\n{item.name} (last stock: {item.stock})")
        sold = ask_int("  Sold today: ", allow_blank=True)
        if sold is None:
            continue
        stock_left = ask_int("  Stock left now: ")
        item.record_day(sold, stock_left)
        warn_if_low(item)


def warn_if_low(item):
    level = item.priority()
    if level is None:
        return
    days = item.days_left()
    if days == 0:
        when = "none left"
    elif days == float("inf"):
        when = "no sales trend yet"
    else:
        when = f"about {days:.1f} days left"
    print(f"  ** WARNING [{level}]: {item.name} is running low ({when}).")


def show_status(inventory):
    if not inventory:
        print("  No items yet.")
        return
    print(f"\n{'Item':<20}{'Stock':>7}{'Avg/day':>9}{'Days left':>11}"
          f"{'Trend':>9}{'Method':>9}")
    print("-" * 65)
    for item in inventory.values():
        method = "ML" if item.uses_ml() else "avg"
        print(f"{item.name:<20}{item.stock:>7}"
              f"{item.avg_daily_sales():>9.1f}{days_text(item.days_left()):>11}"
              f"{item.trend_label():>9}{method:>9}")


def restock_summary(inventory):
    """Print items needing restock, most urgent first."""
    needed = [i for i in inventory.values() if i.priority() is not None]
    if not needed:
        print("\n  All items are well stocked. Nothing to restock.")
        return

    # Sort: URGENT before SOON, then fewest days left, then fastest sellers.
    order = {"URGENT": 0, "SOON": 1}
    needed.sort(key=lambda i: (order[i.priority()],
                               i.days_left(),
                               -i.avg_daily_sales()))

    print("\n=== RESTOCK LIST (most urgent first) ===")
    for rank, item in enumerate(needed, start=1):
        print(f"{rank}. [{item.priority():<6}] {item.name:<20} "
              f"stock: {item.stock:<4} "
              f"days left: {days_text(item.days_left()):<5} "
              f"trend: {item.trend_label()}")


# 
# Main session loop
# 
MENU = """
==== DUKA STOCK ADVISOR (ML) ====
1. Add a new item
2. Record today's sales and stock
3. View stock status
4. Restock summary
5. Save and quit
"""


def main():
    inventory = load_inventory()
    if inventory:
        print(f"Loaded {len(inventory)} item(s) from the last session.")

    while True:
        print(MENU)
        choice = input("Choose 1-5: ").strip()
        if choice == "1":
            add_item(inventory)
        elif choice == "2":
            record_sales(inventory)
        elif choice == "3":
            show_status(inventory)
        elif choice == "4":
            restock_summary(inventory)
        elif choice == "5":
            save_inventory(inventory)
            print("Saved. Kwaheri!")
            break
        else:
            print("  Please choose a number from 1 to 5.")


if __name__ == "__main__":
    main()