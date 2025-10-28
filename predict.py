from load_data import load_theta

def estimate_price(mileage, theta0, theta1):
    """Calculate estimated price using the linear regression formula"""
    return theta0 + (theta1 * mileage)

def main():
    # Load trained parameters
    theta0, theta1 = load_theta()
    
    print("=" * 50)
    print("Car Price Prediction Based on Mileage")
    print("=" * 50)
    
    if theta0 == 0 and theta1 == 0:
        print("\nWarning: Model hasn't been trained yet.")
        print("Theta values are set to 0. Please run train.py first.\n")
    
    try:
        mileage = float(input("\nEnter the mileage (km): "))
        
        if mileage < 0:
            print("Error: Mileage cannot be negative.")
            return
        
        estimated_price = estimate_price(mileage, theta0, theta1)
        
        print(f"\nEstimated price for {mileage:.0f} km: ${estimated_price:.2f}")
        
    except ValueError:
        print("Error: Please enter a valid number.")
    except KeyboardInterrupt:
        print("\n\nProgram interrupted.")

if __name__ == "__main__":
    main()