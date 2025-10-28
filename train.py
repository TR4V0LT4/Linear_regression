import json
from load_data import load_data
import matplotlib.pyplot as plt

def estimate_price(mileage, theta0, theta1):
    """Calculate estimated price using the linear regression formula"""
    return theta0 + (theta1 * mileage)

def normalize_data(data):
    """Normalize data to range [0, 1] for better convergence"""
    min_val = min(data)
    max_val = max(data)
    range_val = max_val - min_val
    
    if range_val == 0:
        return [0] * len(data), min_val, max_val
    
    normalized = [(x - min_val) / range_val for x in data]
    return normalized, min_val, max_val

def denormalize_theta(theta0, theta1, mileage_min, mileage_max, price_min, price_max):
    """Convert normalized theta back to original scale"""
    mileage_range = mileage_max - mileage_min
    price_range = price_max - price_min
    
    if mileage_range == 0:
        mileage_range = 1
    if price_range == 0:
        price_range = 1
    
    theta1_original = theta1 * (price_range / mileage_range)
    theta0_original = price_min + theta0 * price_range - theta1_original * mileage_min
    
    return theta0_original, theta1_original

def train_model(mileages, prices, learning_rate=0.1, iterations=1000):
    """Train the linear regression model using gradient descent"""
    m = len(mileages)
    
    # Normalize data for better convergence
    norm_mileages, mileage_min, mileage_max = normalize_data(mileages)
    norm_prices, price_min, price_max = normalize_data(prices)
    
    theta0 = 0.0
    theta1 = 0.0
    
    costs = []
    
    print(f"Training model with {iterations} iterations...")
    print(f"Learning rate: {learning_rate}")
    print(f"Dataset size: {m} samples\n")
    
    for iteration in range(iterations):
        # Calculate predictions and errors
        tmp_theta0 = 0.0
        tmp_theta1 = 0.0
        
        for i in range(m):
            estimated = estimate_price(norm_mileages[i], theta0, theta1)
            error = estimated - norm_prices[i]
            tmp_theta0 += error
            tmp_theta1 += error * norm_mileages[i]
        
        # Update theta values simultaneously
        tmp_theta0 = learning_rate * (tmp_theta0 / m)
        tmp_theta1 = learning_rate * (tmp_theta1 / m)
        
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1
        
        # Calculate cost (MSE) for monitoring
        if iteration % 100 == 0:
            cost = sum((estimate_price(norm_mileages[i], theta0, theta1) - norm_prices[i]) ** 2 
                      for i in range(m)) / (2 * m)
            costs.append(cost)
            print(f"Iteration {iteration}: Cost = {cost:.6f}")
    
    # Denormalize theta values
    theta0_original, theta1_original = denormalize_theta(
        theta0, theta1, mileage_min, mileage_max, price_min, price_max
    )
    
    return theta0_original, theta1_original, costs

def save_theta(theta0, theta1):
    """Save theta values to a JSON file"""
    data = {
        'theta0': theta0,
        'theta1': theta1
    }
    
    with open('theta.json', 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\nTheta values saved to theta.json")

def plot_results(mileages, prices, theta0, theta1):
    """Visualize the data and the regression line"""
    plt.figure(figsize=(12, 7))
    
    # Plot original data points
    plt.scatter(mileages, prices, color='blue', alpha=0.6, s=100, 
                edgecolors='darkblue', linewidth=1.5, label='Actual prices', zorder=3)
    
    # Plot regression line
    min_mileage = min(mileages)
    max_mileage = max(mileages)
    x_line = [min_mileage, max_mileage]
    y_line = [estimate_price(x, theta0, theta1) for x in x_line]
    plt.plot(x_line, y_line, color='red', linewidth=3, 
             label=f'Regression line: y = {theta0:.2f} + {theta1:.6f}x', zorder=2)
    
    # Add prediction lines for each point
    for i in range(len(mileages)):
        predicted = estimate_price(mileages[i], theta0, theta1)
        plt.plot([mileages[i], mileages[i]], [prices[i], predicted], 
                color='gray', linestyle='--', alpha=0.3, linewidth=1, zorder=1)
    
    plt.xlabel('Mileage (km)', fontsize=12, fontweight='bold')
    plt.ylabel('Price ($)', fontsize=12, fontweight='bold')
    plt.title('Car Price vs Mileage - Linear Regression\nBlue dots: Actual data | Red line: Fitted model | Gray dashes: Prediction errors', 
              fontsize=14, fontweight='bold', pad=20)
    plt.legend(fontsize=11, loc='upper right')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    #plt.savefig('regression_plot.png', dpi=300)
    plt.show()

def calculate_metrics(mileages, prices, theta0, theta1):
    """Calculate multiple precision metrics for the model"""
    n = len(prices)
    predictions = [estimate_price(mileages[i], theta0, theta1) for i in range(n)]
    
    # Mean of actual prices
    mean_price = sum(prices) / n
    
    # 1. R-squared (R²) - Coefficient of Determination
    ss_tot = sum((prices[i] - mean_price) ** 2 for i in range(n))
    ss_res = sum((prices[i] - predictions[i]) ** 2 for i in range(n))
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    
    return {
        'r_squared': r_squared,
        'predictions': predictions
    }

def display_predictions_table(mileages, prices, predictions):
    """Display a comparison table of actual vs predicted prices"""
    print("\n" + "=" * 70)
    print("📋 PREDICTIONS vs ACTUAL PRICES")
    print("=" * 70)
    print(f"{'Mileage (km)':<15} {'Actual Price':<15} {'Predicted Price':<18} {'Error':<12}")
    print("-" * 70)
    
    for i in range(len(mileages)):
        error = predictions[i] - prices[i]
        print(f"{mileages[i]:<15.0f} ${prices[i]:<14.2f} ${predictions[i]:<17.2f} ${error:<11.2f}")

def main():
    print("=" * 70)
    print("LINEAR REGRESSION TRAINING PROGRAM")
    print("=" * 70)
    print()
    
    # Load data
    try:
        mileages, prices = load_data('data.csv')
        print(f"✅ Loaded {len(mileages)} data points from data.csv\n")
    except FileNotFoundError:
        print("❌ Error: data.csv not found. Please create the file with your data.")
        return
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    # Train model
    theta0, theta1, costs = train_model(mileages, prices, learning_rate=0.1, iterations=1000)
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETED!")
    print("=" * 70)
    print(f"θ0 (intercept): {theta0:.2f}")
    print(f"θ1 (slope): {theta1:.6f}")
    # Save parameters
    save_theta(theta0, theta1)
    
    
    # Calculate precision metrics
    metrics = calculate_metrics(mileages, prices, theta0, theta1)
    
    # Display predictions table
    display_predictions_table(mileages, prices, metrics['predictions'])
    
    # Plot results
    print("\n📈 Generating visualization...")
    plot_results(mileages, prices, theta0, theta1)

if __name__ == "__main__":
    main()