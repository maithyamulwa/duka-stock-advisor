# Duka Stock Advisor

A Python tool that helps a small shopkeeper (*duka* owner) keep on top of stock. The shopkeeper reports daily sales and stock levels, and the advisor tracks each item, warns when something is running low, and produces a restock list in order of priority.

# Problem

Small shops often run out of fast-selling items before the owner notices, which means lost sales. Tracking stock by memory or on paper makes it hard to know what to reorder first. Duka Stock Advisor turns daily sales and stock reports into clear, prioritized restock advice.

# Features

- Record daily sales and current stock for each item during a session
- Track every item's stock level over time
- Warn when an item is running low
- Generate a summary restock list ordered by priority

# How It Works

1. The shopkeeper enters daily sales and stock levels for each item.
2. The advisor updates its record of every item.
3. Items that fall below their low-stock threshold trigger a warning.
4. At the end of the session, it prints a restock list with the most urgent items first.

# Getting Started

### Requirements

- Python 3.9 or newer

### Run

```bash
git clone https://www.github.com/maithyamulwa/duka-stock-advisor
cd duka-stock-advisor
python main.py
```

> Update the file name above if your entry point is different.

## Example Session

```
Item: sugar
Sold today: 12
Stock left: 4
⚠ Low stock: sugar

--- Restock List (priority order) ---
1. sugar   (4 left, selling fast)
2. milk    (6 left)
3. bread   (9 left)
```

> Replace with real output from your program.

## Project Structure

```
duka-stock-advisor/
├── main.py        # Entry point
├── README.md
└── ...
```

> Adjust to match your actual files.

## Roadmap

- [ ] Save data between sessions
- [ ] Per-item custom low-stock thresholds
- [ ] Use sales trends to predict how soon items will run out

## Author

Mulwa
