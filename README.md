# Inventory & Warehouse Management System (starter)

## Requirements
- Python 3.10+
- VS Code

## Setup
Open this folder in VS Code, then in the terminal run:

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Install packages:
```bash
pip install -r requirements.txt
```

Run:
```bash
streamlit run app.py
```

The browser will open the dashboard.

## Demo login
- Admin: `admin` / `admin123`
- Manager: `manager` / `manager123` (can give discounts)
- Staff: `staff` / `staff123`

## Included modules
1. User authentication and role management
2. Product management
3. Stock inventory tracking
4. Supplier management
5. Purchase order management
6. Sales management
7. Order processing and billing
8. Reporting and analytics
9. Demand forecasting (simple 7-day average baseline)
10. Alerts and notifications

## Important notes
- This is a classroom MVP / starting implementation, not production-ready software.
- The demo passwords are stored as plain text for simplicity. Do not use this for real customers or business data.
- The forecasting page currently uses a simple 7-day average, not a trained ML model.
- Purchases currently support one product per transaction. Sales support multiple items and per-item discounts (Admin/Manager only).
- Back up `inventory.db` before making changes.
