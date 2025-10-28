import csv
import json
import os

def load_data(filename):
    """Load data from CSV file"""
    mileages = []
    prices = []
    
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mileages.append(float(row['km']))
            prices.append(float(row['price']))
    
    return mileages, prices

def load_theta():
    """Load theta0 and theta1 from file"""
    if not os.path.exists('theta.json'):
        print("❌ Error: theta.json not found. Please run train.py first.")
        return None, None
    
    with open('theta.json', 'r') as f:
        data = json.load(f)
        return data['theta0'], data['theta1']