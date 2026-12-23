# Weather Sales Analysis - Business Case
**Educational Data Engineering Case Study**

## 📋 Project Overview
This project analyzes the relationship between weather patterns and sales data using machine learning techniques. The analysis combines historical sales data with real-time weather data from the OpenWeather API to build predictive models for sales forecasting.

**Location**: Jakarta, Indonesia  
**Time Period**: 2024 (January - December)  
**Model**: Random Forest Regressor  

## 🎯 Business Objectives
- Understand the correlation between weather conditions and sales performance
- Build a predictive model to forecast sales based on weather patterns
- Provide actionable insights for business planning and inventory management
- Demonstrate data engineering and machine learning capabilities

## 🛠️ Technology Stack
- **Python 3.x** - Main programming language
- **Pandas** - Data manipulation and analysis
- **Scikit-learn** - Machine learning algorithms
- **OpenWeather API** - Weather data source
- **Jupyter Notebook** - Interactive development environment
- **Git** - Version control

## 📁 Project Structure
```
weather-analysis-business-case/
├── README.md
├── .gitignore
├── weather_sales_analysis.ipynb          # Main analysis notebook
├── weather_sales_2024_MINIMAL.py         # Minimal Python script version
└── data/                                  # Data folder
    ├── sales_pt_abc_2024.csv             # Original sales data
    ├── sales_clean_2024.csv              # Cleaned sales data
    ├── jakarta_weather_2024_daily.csv    # Weather data (generated)
    ├── sales_weather_daily_for_looker.csv # Merged dataset for analysis
    └── rf_sales_weather_model.joblib     # Trained model (generated)
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn requests tqdm joblib
```

### Environment Setup
1. Get an API key from [OpenWeather](https://openweathermap.org/api)
2. Set environment variable:
   ```bash
   export OPENWEATHER_API_KEY="your_api_key_here"
   ```

### Running the Analysis
1. Clone this repository
2. Install required dependencies
3. Open `weather_sales_analysis.ipynb` in Jupyter Notebook
4. Run all cells sequentially

## 📊 Data Sources
- **Sales Data**: Synthetic sales records for the fictional PT ABC (2024), created for an educational case study; not confidential company data.
- **Weather Data**: OpenWeather API (Jakarta coordinates: -6.2088, 106.8456)

## 🔍 Key Features
- **Data Collection**: Automated weather data fetching with retry logic
- **Feature Engineering**: Temporal features, weather categorization, precipitation indicators
- **Machine Learning**: Random Forest regression with feature importance analysis
- **Performance Metrics**: RMSE, MAE, R² score evaluation
- **Data Export**: Looker-ready dataset generation

## 📈 Model Performance
The Random Forest model provides:
- **Feature Importance Analysis**: Identifies key weather factors affecting sales
- **Sales Prediction**: Forecasts based on weather conditions and temporal patterns
- **Business Insights**: Actionable recommendations for inventory and marketing

## 🎯 Business Value
- **Sales Forecasting**: Predict sales performance based on weather forecasts
- **Inventory Optimization**: Adjust stock levels based on weather-driven demand patterns
- **Marketing Strategy**: Time promotions and campaigns with weather conditions
- **Risk Management**: Identify weather-related sales risks and opportunities

## 👨‍💻 Author
**Business Case Project**  
Clavino Ourizqi Rachmadi
Data Engineer Intern Position - Carbonethics

## 📄 License
This project is created for educational and assessment purposes as part of the Data Engineer Intern application process at Carbonethics.

## 🔗 Additional Notes
- Weather data is cached locally to minimize API calls
- Model is saved as `.joblib` for future predictions
- All data preprocessing steps are documented in the notebook
- Code includes comprehensive error handling and validation
