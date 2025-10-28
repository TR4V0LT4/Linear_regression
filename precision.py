from load_data import load_data, load_theta

def estimate_price(mileage, theta0, theta1):
    """Calculate estimated price using the linear regression formula"""
    return theta0 + (theta1 * mileage)

def calculate_precision_metrics(mileages, prices, theta0, theta1):
    """Calculate comprehensive precision metrics"""
    n = len(prices)
    predictions = [estimate_price(mileages[i], theta0, theta1) for i in range(n)]
    errors = [predictions[i] - prices[i] for i in range(n)]
    abs_errors = [abs(e) for e in errors]
    
    # Mean of actual prices
    mean_price = sum(prices) / n
    
    # 1. R² (Coefficient of Determination)
    ss_tot = sum((prices[i] - mean_price) ** 2 for i in range(n))
    ss_res = sum((prices[i] - predictions[i]) ** 2 for i in range(n))
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # 2. Mean Absolute Error (MAE)
    mae = sum(abs_errors) / n
    
    # 3. Mean Squared Error (MSE) and RMSE
    mse = sum((prices[i] - predictions[i]) ** 2 for i in range(n)) / n
    rmse = mse ** 0.5
    
    # 4. Mean Absolute Percentage Error (MAPE)
    mape = (sum(abs((prices[i] - predictions[i]) / prices[i]) for i in range(n)) / n) * 100
    
    # 5. Standard Deviation of Errors
    mean_error = sum(errors) / n
    std_error = (sum((e - mean_error) ** 2 for e in errors) / n) ** 0.5
    
    # 6. Max and Min Errors
    max_error = max(abs_errors)
    min_error = min(abs_errors)
    max_overestimate = max(errors)
    max_underestimate = min(errors)
    
    # 7. Accuracy percentage (within certain threshold)
    threshold_10_percent = sum(1 for i in range(n) if abs_errors[i] / prices[i] <= 0.10)
    threshold_20_percent = sum(1 for i in range(n) if abs_errors[i] / prices[i] <= 0.20)
    
    return {
        'r_squared': r_squared,
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'mape': mape,
        'std_error': std_error,
        'max_error': max_error,
        'min_error': min_error,
        'max_overestimate': max_overestimate,
        'max_underestimate': max_underestimate,
        'within_10_percent': threshold_10_percent,
        'within_20_percent': threshold_20_percent,
        'predictions': predictions,
        'errors': errors,
        'n': n
    }

def display_detailed_report(metrics):
    """Display a comprehensive precision report"""
    print("\n" + "=" * 80)
    print(" " * 25 + "🎯 PRECISION ANALYSIS REPORT")
    print("=" * 80)
    
    # Overall Model Performance
    print("\n📊 OVERALL MODEL PERFORMANCE")
    print("-" * 80)
    print(f"R² Score: {metrics['r_squared']:.4f} ({metrics['r_squared']*100:.2f}%)")
    print("├─ Interpretation: ", end="")
    if metrics['r_squared'] >= 0.9:
        print("⭐ EXCELLENT - Model explains >90% of variance")
    elif metrics['r_squared'] >= 0.7:
        print("✅ GOOD - Model explains most of the variance")
    elif metrics['r_squared'] >= 0.5:
        print("⚠️  MODERATE - Model captures some patterns")
    else:
        print("❌ WEAK - Linear model may not be appropriate")
    
    # Error Metrics
    print("\n\n📏 ERROR METRICS (How far off are predictions?)")
    print("-" * 80)
    print(f"Mean Absolute Error (MAE):           ${metrics['mae']:.2f}")
    print(f"├─ Average prediction error")
    print(f"\nRoot Mean Squared Error (RMSE):      ${metrics['rmse']:.2f}")
    print(f"├─ Emphasizes larger errors")
    print(f"\nMean Absolute Percentage Error:      {metrics['mape']:.2f}%")
    print(f"├─ Average error as percentage of actual price")
    print(f"\nStandard Deviation of Errors:        ${metrics['std_error']:.2f}")
    print(f"└─ How much errors vary from the mean error")
    
    # Extreme Errors
    print("\n\n🔍 EXTREME ERRORS")
    print("-" * 80)
    print(f"Maximum Error (worst case):          ${metrics['max_error']:.2f}")
    print(f"Minimum Error (best case):           ${metrics['min_error']:.2f}")
    print(f"Largest Overestimation:              ${metrics['max_overestimate']:.2f}")
    print(f"└─ Model predicted too high")
    print(f"Largest Underestimation:             ${abs(metrics['max_underestimate']):.2f}")
    print(f"└─ Model predicted too low")
    
    # Accuracy Thresholds
    print("\n\n✅ ACCURACY THRESHOLDS")
    print("-" * 80)
    within_10 = (metrics['within_10_percent'] / metrics['n']) * 100
    within_20 = (metrics['within_20_percent'] / metrics['n']) * 100
    print(f"Predictions within ±10% of actual:   {metrics['within_10_percent']}/{metrics['n']} ({within_10:.1f}%)")
    print(f"Predictions within ±20% of actual:   {metrics['within_20_percent']}/{metrics['n']} ({within_20:.1f}%)")
    
    print("\n" + "=" * 80)


def main():
    try:
        mileages, prices = load_data('data.csv')
    except FileNotFoundError:
        print("\n❌ Error: data.csv not found.")
        return
    except Exception as e:
        print(f"\n❌ Error loading data: {e}")
        return
    # Load trained parameters
    theta0, theta1 = load_theta()
    if theta0 is None:
        return
    
    # Calculate metrics
    metrics = calculate_precision_metrics(mileages, prices, theta0, theta1)
    
    # Display reports
    display_detailed_report(metrics)
    # display_error_analysis(mileages, prices, metrics['predictions'], metrics['errors'])
    
if __name__ == "__main__":
    main()