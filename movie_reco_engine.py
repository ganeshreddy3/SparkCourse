from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, FloatType, StringType
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

# 1. Start Spark Session
spark = SparkSession.builder \
    .appName("MovieRecommendationALS") \
    .config("spark.executor.memory", "2g") \
    .getOrCreate()

# 2. Define Schemas for Ratings & Movies
ratings_schema = StructType([
    StructField("userId", IntegerType(), True),
    StructField("movieId", IntegerType(), True),
    StructField("rating", FloatType(), True),
    StructField("timestamp", StringType(), True)
])

movies_schema = StructType([
    StructField("movieId", IntegerType(), True),
    StructField("title", StringType(), True),
    StructField("genres", StringType(), True)
])

# 3. Load Dataset (adjust path to your dataset files)
ratings = spark.read.csv("ratings.dat", sep="::", schema=ratings_schema)
movies = spark.read.csv("movies.dat", sep="::", schema=movies_schema)

print(f"Ratings count: {ratings.count()}, Movies count: {movies.count()}")

# 4. Split into Training & Test Sets
(training, test) = ratings.randomSplit([0.8, 0.2], seed=42)

# 5. Build ALS Model
als = ALS(
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    nonnegative=True,
    coldStartStrategy="drop"
)

# 6. Hyperparameter Tuning using Cross Validation
param_grid = ParamGridBuilder() \
    .addGrid(als.rank, [10, 20]) \
    .addGrid(als.maxIter, [10, 15]) \
    .addGrid(als.regParam, [0.05, 0.1]) \
    .build()

evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)

cv = CrossValidator(
    estimator=als,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=3
)

# Train model
cv_model = cv.fit(training)
best_model = cv_model.bestModel

print(f"Best rank: {best_model.rank}")
print(f"Best maxIter: {best_model._java_obj.parent().getMaxIter()}")
print(f"Best regParam: {best_model._java_obj.parent().getRegParam()}")

# 7. Evaluate on Test Data
predictions = best_model.transform(test)
rmse = evaluator.evaluate(predictions)
print(f"Root-mean-square error (RMSE) = {rmse}")

# 8. Generate Top 10 Movie Recommendations for All Users
user_recs = best_model.recommendForAllUsers(10)

# Join with movie titles for better readability
user_recs_with_titles = user_recs \
    .withColumn("recommendations", user_recs["recommendations"]) \
    .select("userId", "recommendations")

# Explode recommendations into rows
from pyspark.sql.functions import explode, col
user_recs_exploded = user_recs_with_titles \
    .withColumn("rec", explode(col("recommendations"))) \
    .select("userId", col("rec.movieId"), col("rec.rating"))

# Add movie titles
user_recs_named = user_recs_exploded.join(movies, "movieId").select("userId", "title", "rating")

# Show recommendations for a few users
user_recs_named.filter(col("userId") == 1).show(truncate=False)

# 9. Stop Spark
spark.stop()