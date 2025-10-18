# PySpark Ecommerce Log Analysis with Machine Learning

A comprehensive PySpark-based ecommerce log analysis system that processes clickstream and transaction data to extract insights, perform sessionization, engineer features, and apply machine learning models for user behavior prediction and clustering.

## 🚀 Features

### Data Processing Pipeline
- **Data Loading**: Load clickstream and transaction data from CSV files with proper schema validation
- **Data Cleaning**: Remove null values, filter invalid records, and ensure data quality
- **Sessionization**: Identify user sessions using time-based thresholds (30-minute gap)
- **Feature Engineering**: Create session-level and user-level features for machine learning

### Analytics & Insights
- **User Behavior Analysis**: Track user activity patterns, session metrics, and engagement
- **Product Performance**: Analyze product views, cart additions, and conversion rates
- **Geographic Analysis**: Understand user distribution and revenue by location
- **Device & Browser Analytics**: Analyze usage patterns across different platforms
- **Category Performance**: Evaluate performance metrics by product category
- **Recommendation Engine**: Generate product recommendations based on user behavior

### Machine Learning Models
- **Logistic Regression**: Predict purchase intent per session using session features
- **K-Means Clustering**: Segment users into behavioral clusters
- **Feature Scaling**: StandardScaler for optimal model performance
- **Model Evaluation**: AUC for classification, Silhouette score for clustering

### Data Persistence
- **Parquet Format**: Save processed features and model predictions
- **Structured Output**: Organized data for downstream analysis and reporting

## 📁 Project Structure

```
recommend/
├── main.py                 # Main analysis pipeline
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── clickstream_log.csv   # Sample clickstream data (generated)
├── transactions_log.csv   # Sample transaction data (generated)
├── user_features.parquet # User-level features (generated)
├── session_features.parquet # Session-level features (generated)
├── lr_session_predictions.parquet # ML predictions (generated)
└── kmeans_user_clusters.parquet # User clusters (generated)
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- Java 8 or 11 (required for PySpark)
- Apache Spark 3.5.0

### Setup
1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd recommend
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Java (if not already installed):**
   ```bash
   # On macOS with Homebrew
   brew install openjdk@11
   
   # On Ubuntu/Debian
   sudo apt-get install openjdk-11-jdk
   
   # On Windows
   # Download and install OpenJDK 11
   ```

4. **Set JAVA_HOME environment variable:**
   ```bash
   export JAVA_HOME=/path/to/java
   # Add to your ~/.bashrc or ~/.zshrc for persistence
   ```

## 🚀 Usage

### Running the Analysis
```bash
python main.py
```

The script will automatically:
1. Create sample CSV data files
2. Load and clean the data
3. Perform sessionization
4. Engineer features
5. Train machine learning models
6. Generate insights and recommendations
7. Save results to Parquet files

### Key Output Files
- `user_features.parquet`: User-level aggregated features
- `session_features.parquet`: Session-level features
- `lr_session_predictions.parquet`: Purchase prediction results
- `kmeans_user_clusters.parquet`: User clustering results

## 📊 Data Schema

### Clickstream Data
```python
clickstream_schema = StructType([
    StructField("event_id", StringType(), True),
    StructField("user_id", StringType(), True),
    StructField("timestamp", TimestampType(), True),
    StructField("page_url", StringType(), True),
    StructField("action", StringType(), True)  # 'view', 'add_to_cart', etc.
])
```

### Transaction Data
```python
transaction_schema = StructType([
    StructField("transaction_id", StringType(), True),
    StructField("user_id", StringType(), True),
    StructField("timestamp", TimestampType(), True),
    StructField("product_id", StringType(), True),
    StructField("quantity", IntegerType(), True),
    StructField("price", DoubleType(), True)
])
```

## 🔧 Configuration

### Sessionization Parameters
- **Session Threshold**: 30 minutes (1800 seconds)
- **Time Window**: Configurable based on business requirements

### Machine Learning Parameters
- **Logistic Regression**: Binary classification for purchase prediction
- **K-Means Clustering**: 3 clusters (configurable)
- **Train/Test Split**: 80/20 ratio
- **Feature Scaling**: StandardScaler with mean and standard deviation

## 📈 Analytics Output

### Session-Level Features
- Session duration
- Pages viewed per session
- Distinct pages viewed
- Purchase indicators

### User-Level Features
- Total sessions
- Average session duration
- Total pages viewed
- Purchase history
- Total amount spent
- Distinct products purchased

### Machine Learning Results
- **Purchase Prediction**: AUC score for session purchase likelihood
- **User Clustering**: Silhouette score for cluster quality
- **Feature Importance**: Model coefficients and feature weights

## 🎯 Use Cases

### Business Intelligence
- **Customer Segmentation**: Identify high-value, at-risk, and new customer segments
- **Product Analytics**: Understand product performance and user preferences
- **Session Analysis**: Optimize user experience based on session patterns
- **Geographic Insights**: Regional performance and market analysis

### Machine Learning Applications
- **Purchase Prediction**: Predict likelihood of purchase in current session
- **User Clustering**: Segment users for targeted marketing campaigns
- **Recommendation Systems**: Generate personalized product recommendations
- **Churn Prediction**: Identify users at risk of churning

### Data Science Workflows
- **Feature Engineering**: Create meaningful features from raw log data
- **Model Training**: Train and evaluate machine learning models
- **Data Pipeline**: End-to-end data processing and analysis
- **Scalable Analytics**: Handle large-scale ecommerce data efficiently

## 🔍 Technical Details

### PySpark Components
- **DataFrames**: Structured data processing
- **Window Functions**: Session identification and feature engineering
- **MLlib**: Machine learning algorithms and feature transformers
- **SQL Functions**: Complex aggregations and transformations

### Performance Optimizations
- **Adaptive Query Execution**: Enabled for better performance
- **Partition Coalescing**: Optimized data distribution
- **Caching**: Strategic DataFrame caching for iterative operations
- **Broadcast Joins**: Efficient join operations for large datasets

## 📝 Example Output

```
=== SESSIONIZATION TRANSFORMATION ===
Clickstream data with session IDs:
+------+-------------------+------+------------------+-------------+----------+
|user_id|timestamp         |action|time_diff_seconds|session_start|session_id|
+------+-------------------+------+------------------+-------------+----------+
|user1  |2024-01-15 10:00:00|view  |null             |1            |user1_1   |
|user1  |2024-01-15 10:01:30|view  |90               |0            |user1_1   |
+------+-------------------+------+------------------+-------------+----------+

=== MACHINE LEARNING WITH SPARK MLLIB ===
Logistic Regression Test AUC: 0.85
K-Means Silhouette Score (k=3): 0.72

=== ANALYSIS COMPLETE ===
Session features created: 15 sessions
User features created: 5 users
ML-ready session data: 15 sessions
Machine learning models trained and evaluated successfully!
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Apache Spark and PySpark community
- Spark MLlib documentation
- Ecommerce analytics best practices
- Data engineering community insights

## 📞 Support

For questions, issues, or contributions, please:
- Open an issue on GitHub
- Check the documentation
- Review the code comments for implementation details

---

**Note**: This project is designed for educational and demonstration purposes. For production use, consider additional considerations like data security, scalability, and monitoring.
