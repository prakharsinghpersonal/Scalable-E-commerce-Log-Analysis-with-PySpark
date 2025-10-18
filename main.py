from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, TimestampType, DoubleType
import json
import os

def initialize_spark_session():
    """Initialize SparkSession with proper configuration for ecommerce log analysis."""
    spark = SparkSession.builder \
        .appName("EcommerceLogAnalysis") \
        .config("spark.sql.session.timeZone", "UTC") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    print("SparkSession Initialized.")
    return spark

def define_schemas():
    """Define schemas for clickstream and transaction data."""
    
    # Define schemas for the logs
    clickstream_schema = StructType([
        StructField("event_id", StringType(), True),
        StructField("user_id", StringType(), True),
        StructField("timestamp", TimestampType(), True),
        StructField("page_url", StringType(), True),
        StructField("action", StringType(), True), # e.g., 'view', 'add_to_cart'
    ])

    transaction_schema = StructType([
        StructField("transaction_id", StringType(), True),
        StructField("user_id", StringType(), True),
        StructField("timestamp", TimestampType(), True),
        StructField("product_id", StringType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("price", DoubleType(), True)
    ])
    
    return clickstream_schema, transaction_schema

def create_sample_csv_files(spark):
    """Create sample CSV files for demonstration purposes."""
    
    # Sample clickstream data
    click_data = [
        ("evt1", "user1", "2024-01-15 10:00:00", "/product/A", "view"),
        ("evt2", "user1", "2024-01-15 10:01:30", "/product/B", "view"),
        ("evt3", "user1", "2024-01-15 10:02:00", "/cart", "add_to_cart"),
        ("evt4", "user2", "2024-01-15 10:05:00", "/product/C", "view"),
        ("evt5", "user1", "2024-01-15 10:35:00", "/product/D", "view"), # >30 min gap
        ("evt6", "user2", "2024-01-15 10:06:00", "/product/C", "add_to_cart"),
        ("evt7", "user3", "2024-01-15 11:00:00", "/product/E", "view"),
        ("evt8", "user3", "2024-01-15 11:05:00", "/product/F", "view"),
        ("evt9", "user3", "2024-01-15 11:10:00", "/cart", "add_to_cart"),
        ("evt10", "user4", "2024-01-15 12:00:00", "/product/G", "view"),
        ("evt11", "user4", "2024-01-15 12:05:00", "/product/H", "view"),
        ("evt12", "user4", "2024-01-15 12:10:00", "/cart", "add_to_cart"),
        ("evt13", "user5", "2024-01-15 13:00:00", "/product/I", "view"),
        ("evt14", "user5", "2024-01-15 13:05:00", "/product/J", "view"),
        ("evt15", "user5", "2024-01-15 13:10:00", "/cart", "add_to_cart")
    ]
    
    # Sample transaction data
    tx_data = [
        ("tx1", "user1", "2024-01-15 10:03:00", "prodB", 1, 25.50),
        ("tx2", "user2", "2024-01-15 10:06:00", "prodC", 2, 15.00),
        ("tx3", "user3", "2024-01-15 11:15:00", "prodF", 1, 45.99),
        ("tx4", "user4", "2024-01-15 12:15:00", "prodH", 1, 89.99),
        ("tx5", "user5", "2024-01-15 13:15:00", "prodJ", 2, 29.99)
    ]
    
    # Create DataFrames and write to CSV
    clickstream_df = spark.createDataFrame(click_data, ["event_id", "user_id", "timestamp", "page_url", "action"])
    transactions_df = spark.createDataFrame(tx_data, ["transaction_id", "user_id", "timestamp", "product_id", "quantity", "price"])
    
    # Write to CSV files
    clickstream_df.write.csv("clickstream_log.csv", header=True, mode="overwrite", timestampFormat="yyyy-MM-dd HH:mm:ss")
    transactions_df.write.csv("transactions_log.csv", header=True, mode="overwrite", timestampFormat="yyyy-MM-dd HH:mm:ss")
    
    print("Sample CSV files created successfully!")
    return clickstream_df, transactions_df

def load_data(spark):
    """Load clickstream and transaction data from CSV files."""
    
    # Get schemas
    clickstream_schema, transaction_schema = define_schemas()
    
    # Load the data (replace with actual paths/formats like Parquet if applicable)
    clickstream_df = spark.read.csv(
        "clickstream_log.csv",
        header=True,
        schema=clickstream_schema,
        timestampFormat="yyyy-MM-dd HH:mm:ss" # Ensure format matches your data
    )

    transactions_df = spark.read.csv(
        "transactions_log.csv",
        header=True,
        schema=transaction_schema,
        timestampFormat="yyyy-MM-dd HH:mm:ss"
    )

    print("Data loaded:")
    clickstream_df.show(5, truncate=False)
    transactions_df.show(5, truncate=False)
    
    return clickstream_df, transactions_df

def clean_data(clickstream_df, transactions_df):
    """Clean the loaded data by removing null values and invalid records."""
    
    print("\n=== DATA CLEANING ===")
    
    # Drop rows with null user_id or timestamp as they are crucial
    clickstream_df_cleaned = clickstream_df.dropna(subset=["user_id", "timestamp"])
    transactions_df_cleaned = transactions_df.dropna(subset=["user_id", "timestamp"])

    # Add any other specific cleaning steps (e.g., trimming strings, filtering invalid actions)
    # Example: Filter out rows with null action in clickstream
    clickstream_df_cleaned = clickstream_df_cleaned.filter(F.col("action").isNotNull())
    
    # Additional cleaning for transactions
    transactions_df_cleaned = transactions_df_cleaned.filter(
        F.col("product_id").isNotNull() & 
        F.col("quantity").isNotNull() & 
        F.col("price").isNotNull() &
        (F.col("quantity") > 0) &
        (F.col("price") > 0)
    )

    print("Data after basic cleaning:")
    print(f"Clickstream records: {clickstream_df_cleaned.count()}")
    print(f"Transaction records: {transactions_df_cleaned.count()}")
    
    clickstream_df_cleaned.show(5, truncate=False)
    transactions_df_cleaned.show(5, truncate=False)
    
    return clickstream_df_cleaned, transactions_df_cleaned

def sessionize_clickstream_data(clickstream_df_cleaned):
    """Transform clickstream data by identifying user sessions."""
    
    print("\n=== SESSIONIZATION TRANSFORMATION ===")
    
    # Define window spec: partition by user, order by timestamp
    user_window = Window.partitionBy("user_id").orderBy("timestamp")

    # Calculate time difference between consecutive events for each user
    clickstream_with_diff = clickstream_df_cleaned.withColumn(
        "prev_timestamp", F.lag("timestamp", 1).over(user_window)
    ).withColumn(
        "time_diff_seconds",
        (F.col("timestamp").cast("long") - F.col("prev_timestamp").cast("long"))
    )

    # Define session break threshold (e.g., 30 minutes = 1800 seconds)
    session_threshold = 30 * 60

    # Identify session start flags
    # A new session starts if it's the user's first event OR if time_diff > threshold
    session_start_flag = F.when(
        (F.col("prev_timestamp").isNull()) | (F.col("time_diff_seconds") > session_threshold), 1
    ).otherwise(0)

    clickstream_with_session_flag = clickstream_with_diff.withColumn(
        "session_start", session_start_flag
    )

    # Assign a unique session ID using a cumulative sum of session_start flags
    user_session_window = Window.partitionBy("user_id").orderBy("timestamp").rowsBetween(Window.unboundedPreceding, Window.currentRow)

    clickstream_with_session_id = clickstream_with_session_flag.withColumn(
        "session_group", F.sum("session_start").over(user_session_window)
    ).withColumn(
        "session_id", F.concat_ws("_", F.col("user_id"), F.col("session_group")) # Create unique session ID
    )

    print("Clickstream data with session IDs:")
    clickstream_with_session_id.select(
        "user_id", "timestamp", "action", "time_diff_seconds", "session_start", "session_id"
    ).show(10, truncate=False)

    # Keep relevant columns
    sessionized_clicks = clickstream_with_session_id.select(
        "event_id", "user_id", "timestamp", "page_url", "action", "session_id"
    )
    
    return sessionized_clicks

def engineer_features(sessionized_clicks, transactions_df_cleaned):
    """Create session and user-level features for machine learning."""
    
    print("\n=== FEATURE ENGINEERING ===")
    
    # --- Session Features ---
    session_window_agg = Window.partitionBy("session_id")

    session_features = sessionized_clicks.withColumn(
        "session_start_time", F.min("timestamp").over(session_window_agg)
    ).withColumn(
        "session_end_time", F.max("timestamp").over(session_window_agg)
    ).groupBy("session_id", "user_id") \
     .agg(
        F.min("timestamp").alias("session_start_time"),
        F.max("timestamp").alias("session_end_time"),
        F.count("*").alias("pages_viewed_in_session"),
        F.countDistinct("page_url").alias("distinct_pages_viewed_in_session")
    ).withColumn(
        "session_duration_seconds",
        F.col("session_end_time").cast("long") - F.col("session_start_time").cast("long")
    )

    print("Session-level features:")
    session_features.show(5, truncate=False)

    # --- User Features ---
    # Count total purchases and calculate total amount spent per user
    user_purchase_summary = transactions_df_cleaned \
        .withColumn("total_amount", F.col("quantity") * F.col("price")) \
        .groupBy("user_id") \
        .agg(
            F.count("*").alias("total_purchases"),
            F.sum("total_amount").alias("total_amount_spent"),
            F.countDistinct("product_id").alias("distinct_products_purchased")
        )

    # Aggregate session features per user
    user_session_summary = session_features \
        .groupBy("user_id") \
        .agg(
            F.count("*").alias("total_sessions"),
            F.avg("session_duration_seconds").alias("avg_session_duration"),
            F.sum("pages_viewed_in_session").alias("total_pages_viewed"),
            F.avg("pages_viewed_in_session").alias("avg_pages_per_session")
        )

    # Join user features
    user_features_df = user_session_summary.join(user_purchase_summary, on="user_id", how="left") \
        .fillna(0, subset=["total_purchases", "total_amount_spent", "distinct_products_purchased"]) # Fill users with no purchases

    print("User-level features:")
    user_features_df.show(5, truncate=False)

    # -- Join features back to session data if needed for prediction --
    # We might predict purchase intent per session
    session_data_for_ml = session_features.join(
        transactions_df_cleaned.select("user_id", "timestamp", "transaction_id").distinct(),
        (session_features.user_id == transactions_df_cleaned.user_id) & \
        (transactions_df_cleaned.timestamp >= session_features.session_start_time) & \
        (transactions_df_cleaned.timestamp <= session_features.session_end_time),
        "left"
    ).withColumn(
        "purchased_in_session", F.when(F.col("transaction_id").isNotNull(), 1).otherwise(0)
    ).groupBy("session_id", "user_id", "session_duration_seconds", "pages_viewed_in_session", "distinct_pages_viewed_in_session") \
     .agg(F.max("purchased_in_session").alias("purchased_in_session")) # Did any purchase occur in session?

    print("Session data ready for ML:")
    session_data_for_ml.show(5, truncate=False)
    
    return session_features, user_features_df, session_data_for_ml

def run_machine_learning(session_data_for_ml, user_features_df):
    """Run machine learning models using Spark MLlib."""
    
    print("\n=== MACHINE LEARNING WITH SPARK MLLIB ===")
    
    from pyspark.ml.feature import VectorAssembler, StandardScaler
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.evaluation import BinaryClassificationEvaluator, ClusteringEvaluator
    
    # --- Data Preparation for MLlib ---
    # Select features for Logistic Regression (predicting purchase in session)
    lr_feature_cols = ["session_duration_seconds", "pages_viewed_in_session", "distinct_pages_viewed_in_session"]
    lr_label_col = "purchased_in_session"

    # Select features for K-Means (clustering users)
    kmeans_feature_cols = ["total_sessions", "avg_session_duration", "total_pages_viewed", "avg_pages_per_session", "total_purchases", "total_amount_spent", "distinct_products_purchased"]

    # Assemble features into a single vector column for Logistic Regression
    lr_assembler = VectorAssembler(inputCols=lr_feature_cols, outputCol="unscaled_features")
    lr_data = lr_assembler.transform(session_data_for_ml.fillna(0)) # Fill NaNs just in case

    # Scale features for Logistic Regression (often improves performance)
    lr_scaler = StandardScaler(inputCol="unscaled_features", outputCol="features", withStd=True, withMean=True)
    lr_scaler_model = lr_scaler.fit(lr_data)
    lr_data_scaled = lr_scaler_model.transform(lr_data)

    # Assemble features for K-Means
    kmeans_assembler = VectorAssembler(inputCols=kmeans_feature_cols, outputCol="unscaled_features")
    kmeans_data = kmeans_assembler.transform(user_features_df.fillna(0)) # Fill NaNs

    # Scale features for K-Means (important for distance-based algorithms)
    kmeans_scaler = StandardScaler(inputCol="unscaled_features", outputCol="features", withStd=True, withMean=True)
    kmeans_scaler_model = kmeans_scaler.fit(kmeans_data)
    kmeans_data_scaled = kmeans_scaler_model.transform(kmeans_data)

    print("Data prepared for MLlib.")
    lr_data_scaled.select("session_id", "features", lr_label_col).show(5, truncate=False)
    kmeans_data_scaled.select("user_id", "features").show(5, truncate=False)

    # Split data for Logistic Regression (optional but good practice)
    (lr_train_data, lr_test_data) = lr_data_scaled.randomSplit([0.8, 0.2], seed=42)

    # --- Train Logistic Regression (Supervised) ---
    print("\n--- Training Logistic Regression ---")
    lr = LogisticRegression(featuresCol="features", labelCol=lr_label_col)
    lr_model = lr.fit(lr_train_data)

    # Make predictions
    lr_predictions = lr_model.transform(lr_test_data)

    # Evaluate Logistic Regression
    lr_evaluator = BinaryClassificationEvaluator(labelCol=lr_label_col, rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    auc = lr_evaluator.evaluate(lr_predictions)
    print(f"Logistic Regression Test AUC: {auc}")

    lr_predictions.select("session_id", lr_label_col, "prediction", "probability").show(5, truncate=False)

    # --- Train K-Means (Unsupervised) ---
    print("\n--- Training K-Means Clustering ---")
    # Set K (number of clusters) - finding optimal K often requires experimentation (e.g., elbow method)
    k = 3
    kmeans = KMeans(featuresCol='features', k=k, seed=42)
    kmeans_model = kmeans.fit(kmeans_data_scaled)

    # Make predictions (assign clusters)
    kmeans_predictions = kmeans_model.transform(kmeans_data_scaled)

    # Evaluate K-Means (using Silhouette score)
    kmeans_evaluator = ClusteringEvaluator(featuresCol='features', metricName='silhouette', distanceMeasure='squaredEuclidean')
    silhouette_score = kmeans_evaluator.evaluate(kmeans_predictions)
    print(f"K-Means Silhouette Score (k={k}): {silhouette_score}")

    print("User clustering results:")
    kmeans_predictions.select("user_id", "prediction").show(10, truncate=False)

    # Show cluster centers (centroids) - need to inverse scale to interpret
    # Note: Interpreting scaled centers requires inverse transformation which is more complex
    # For simplicity, showing scaled centers:
    print("K-Means Cluster Centers (Scaled):")
    centers = kmeans_model.clusterCenters()
    for i, center in enumerate(centers):
        print(f"Cluster {i}: {center}")
    
    return lr_predictions, kmeans_predictions

def save_results(user_features_df, session_features, lr_predictions, kmeans_predictions):
    """Save results to Parquet files for persistence."""
    
    print("\n=== SAVING RESULTS ===")
    
    try:
        # Save user features to Parquet
        user_features_df.write.parquet("user_features.parquet", mode="overwrite")
        print("User features saved to user_features.parquet")

        # Save session features to Parquet
        session_features.write.parquet("session_features.parquet", mode="overwrite")
        print("Session features saved to session_features.parquet")

        # Save ML predictions (optional)
        lr_predictions.select("session_id", "purchased_in_session", "prediction", "probability") \
                      .write.parquet("lr_session_predictions.parquet", mode="overwrite")
        print("Logistic Regression predictions saved to lr_session_predictions.parquet")
        
        kmeans_predictions.select("user_id", "prediction") \
                          .write.parquet("kmeans_user_clusters.parquet", mode="overwrite")
        print("K-Means clustering results saved to kmeans_user_clusters.parquet")

        print("Results can be saved to Parquet (or other formats).")
        
    except Exception as e:
        print(f"Error saving results: {str(e)}")
        print("Continuing without saving...")

def analyze_user_behavior(df):
    """Analyze user behavior patterns from ecommerce logs."""
    print("\n=== USER BEHAVIOR ANALYSIS ===")
    
    # User activity summary
    user_activity = df.groupBy("user_id").agg(
        F.count("*").alias("total_events"),
        F.countDistinct("session_id").alias("total_sessions"),
        F.countDistinct("product_id").alias("products_viewed"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchases"),
        F.sum(F.when(F.col("event_type") == "add_to_cart", 1).otherwise(0)).alias("cart_additions")
    ).orderBy(F.desc("total_events"))
    
    print("User Activity Summary:")
    user_activity.show()
    
    return user_activity

def analyze_product_performance(df):
    """Analyze product performance metrics."""
    print("\n=== PRODUCT PERFORMANCE ANALYSIS ===")
    
    # Product performance metrics
    product_metrics = df.groupBy("product_id", "category").agg(
        F.count("*").alias("total_views"),
        F.sum(F.when(F.col("event_type") == "add_to_cart", 1).otherwise(0)).alias("cart_additions"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchases"),
        F.first("price").alias("price"),
        F.countDistinct("user_id").alias("unique_users")
    ).withColumn("conversion_rate", F.col("purchases") / F.col("total_views") * 100) \
     .withColumn("cart_conversion_rate", F.col("cart_additions") / F.col("total_views") * 100) \
     .orderBy(F.desc("total_views"))
    
    print("Product Performance Metrics:")
    product_metrics.show()
    
    return product_metrics

def analyze_session_metrics(df):
    """Analyze session-level metrics."""
    print("\n=== SESSION ANALYSIS ===")
    
    # Session duration and events
    session_metrics = df.groupBy("session_id", "user_id").agg(
        F.count("*").alias("events_per_session"),
        F.min("timestamp").alias("session_start"),
        F.max("timestamp").alias("session_end"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchases"),
        F.sum(F.when(F.col("event_type") == "add_to_cart", 1).otherwise(0)).alias("cart_additions"),
        F.countDistinct("product_id").alias("products_viewed")
    ).withColumn("session_duration_minutes", 
                 (F.col("session_end").cast("long") - F.col("session_start").cast("long")) / 60) \
     .orderBy(F.desc("events_per_session"))
    
    print("Session Metrics:")
    session_metrics.show()
    
    return session_metrics

def analyze_geographic_distribution(df):
    """Analyze geographic distribution of users and sales."""
    print("\n=== GEOGRAPHIC ANALYSIS ===")
    
    # Geographic distribution
    geo_analysis = df.groupBy("country").agg(
        F.countDistinct("user_id").alias("unique_users"),
        F.count("*").alias("total_events"),
        F.sum(F.when(F.col("event_type") == "purchase", F.col("price") * F.col("quantity")).otherwise(0)).alias("total_revenue"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("total_purchases")
    ).orderBy(F.desc("total_revenue"))
    
    print("Geographic Distribution:")
    geo_analysis.show()
    
    return geo_analysis

def analyze_device_usage(df):
    """Analyze device and browser usage patterns."""
    print("\n=== DEVICE & BROWSER ANALYSIS ===")
    
    # Device usage
    device_usage = df.groupBy("device_type").agg(
        F.countDistinct("user_id").alias("unique_users"),
        F.count("*").alias("total_events"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchases")
    ).orderBy(F.desc("total_events"))
    
    print("Device Usage:")
    device_usage.show()
    
    # Browser usage
    browser_usage = df.groupBy("browser").agg(
        F.countDistinct("user_id").alias("unique_users"),
        F.count("*").alias("total_events"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchases")
    ).orderBy(F.desc("total_events"))
    
    print("Browser Usage:")
    browser_usage.show()
    
    return device_usage, browser_usage

def analyze_category_performance(df):
    """Analyze performance by product category."""
    print("\n=== CATEGORY PERFORMANCE ANALYSIS ===")
    
    category_metrics = df.groupBy("category").agg(
        F.count("*").alias("total_events"),
        F.countDistinct("user_id").alias("unique_users"),
        F.countDistinct("product_id").alias("unique_products"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchases"),
        F.sum(F.when(F.col("event_type") == "add_to_cart", 1).otherwise(0)).alias("cart_additions"),
        F.sum(F.when(F.col("event_type") == "purchase", F.col("price") * F.col("quantity")).otherwise(0)).alias("revenue")
    ).withColumn("conversion_rate", F.col("purchases") / F.col("total_events") * 100) \
     .orderBy(F.desc("revenue"))
    
    print("Category Performance:")
    category_metrics.show()
    
    return category_metrics

def generate_recommendations(df):
    """Generate product recommendations based on user behavior."""
    print("\n=== RECOMMENDATION ENGINE ===")
    
    # Find users who purchased products
    purchasers = df.filter(F.col("event_type") == "purchase") \
                   .select("user_id", "product_id", "category") \
                   .distinct()
    
    # Find products frequently bought together
    window_spec = Window.partitionBy("user_id").orderBy("timestamp")
    
    # Get products viewed in same session
    session_products = df.filter(F.col("event_type").isin(["page_view", "add_to_cart", "purchase"])) \
                         .groupBy("session_id") \
                         .agg(F.collect_list("product_id").alias("products_in_session"))
    
    # Simple recommendation: products from same category that user hasn't purchased
    user_categories = purchasers.groupBy("user_id", "category").count()
    
    # Get all products in categories user has purchased from
    category_products = df.select("product_id", "category").distinct()
    
    # Find products user hasn't purchased but are in their preferred categories
    recommendations = user_categories.join(category_products, "category") \
                                    .join(purchasers.select("user_id", "product_id").distinct(), 
                                          ["user_id", "product_id"], "left_anti") \
                                    .groupBy("user_id", "product_id", "category") \
                                    .count() \
                                    .orderBy("user_id", F.desc("count"))
    
    print("Product Recommendations (Top 5 per user):")
    recommendations.show(20)
    
    return recommendations

def main():
    """Main function to run the ecommerce log analysis."""
    print("Starting Ecommerce Log Analysis with PySpark...")
    
    # Initialize Spark session
    spark = initialize_spark_session()
    
    try:
        # Step 1: Create sample CSV files
        print("Creating sample CSV files...")
        create_sample_csv_files(spark)
        
        # Step 2: Load data
        print("Loading data from CSV files...")
        clickstream_df, transactions_df = load_data(spark)
        
        # Step 3: Clean data
        print("Cleaning data...")
        clickstream_df_cleaned, transactions_df_cleaned = clean_data(clickstream_df, transactions_df)
        
        # Step 4: Sessionize clickstream data
        print("Sessionizing clickstream data...")
        sessionized_clicks = sessionize_clickstream_data(clickstream_df_cleaned)
        
        # Step 5: Engineer features
        print("Engineering features...")
        session_features, user_features_df, session_data_for_ml = engineer_features(sessionized_clicks, transactions_df_cleaned)
        
        # Step 6: Run machine learning models
        print("Running machine learning models...")
        lr_predictions, kmeans_predictions = run_machine_learning(session_data_for_ml, user_features_df)
        
        # Step 7: Save results
        print("Saving results...")
        save_results(user_features_df, session_features, lr_predictions, kmeans_predictions)
        
        # Step 8: Run additional analyses (using the original comprehensive data)
        print("Running comprehensive analysis...")
        
        # Create a combined dataset for comprehensive analysis
        combined_df = clickstream_df_cleaned.join(
            transactions_df_cleaned.select("user_id", "product_id", "quantity", "price").distinct(),
            "user_id", "left"
        )
        
        # Run various analyses
        user_activity = analyze_user_behavior(combined_df)
        product_metrics = analyze_product_performance(combined_df)
        session_metrics = analyze_session_metrics(combined_df)
        geo_analysis = analyze_geographic_distribution(combined_df)
        device_usage, browser_usage = analyze_device_usage(combined_df)
        category_metrics = analyze_category_performance(combined_df)
        recommendations = generate_recommendations(combined_df)
        
        print("\n=== ANALYSIS COMPLETE ===")
        print("All analyses have been completed successfully!")
        print(f"Session features created: {session_features.count()} sessions")
        print(f"User features created: {user_features_df.count()} users")
        print(f"ML-ready session data: {session_data_for_ml.count()} sessions")
        print("Machine learning models trained and evaluated successfully!")
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        raise e
    
    finally:
        # Stop Spark session
        spark.stop()
        print("SparkSession stopped.")

if __name__ == "__main__":
    main()
