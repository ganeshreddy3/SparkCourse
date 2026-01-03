from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, FloatType, StringType
from pyspark.sql.functions import explode, col
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

# 1. Start Spark
spark = SparkSession.builder \
    .appName("MovieLensALS") \
    .getOrCreate()

# 2. Define schemas
ratings_schema = StructType([
    StructField("userId", IntegerType(), True),
    StructField("movieId", IntegerType(), True),
    StructField("rating", FloatType(), True),
    StructField("timestamp", IntegerType(), True)
])

movies_schema = StructType([
    StructField("movieId", IntegerType(), True),
    StructField("title", StringType(), True),
    StructField("release_date", StringType(), True),
    StructField("video_release_date", StringType(), True),
    StructField("IMDb_URL", StringType(), True),
])

# 3. Load data (use full Windows paths with forward slashes or double backslashes)
ratings = spark.read.csv("C:/SparkCourse/ml-100k/u.data", sep="\t", schema=ratings_schema)
movies = spark.read.csv("C:/SparkCourse/ml-100k/u.item", sep="|", schema=movies_schema)

print(f"Ratings: {ratings.count()}, Movies: {movies.count()}")

# 4. Train/test split
(training, test) = ratings.randomSplit([0.8, 0.2], seed=42)

# 5. ALS model
als = ALS(
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    rank=10,
    maxIter=10,
    regParam=0.1,
    coldStartStrategy="drop"
)
model = als.fit(training)

# 6. Evaluate model
predictions = model.transform(test)
evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)
rmse = evaluator.evaluate(predictions)
print(f"Root-mean-square error = {rmse}")

# 7. Recommend movies for users
userRecs = model.recommendForAllUsers(5)

userRecs_exploded = userRecs \
    .withColumn("rec", explode(col("recommendations"))) \
    .select("userId", col("rec.movieId"), col("rec.rating"))

userRecs_named = userRecs_exploded.join(movies, "movieId").select("userId", "title", "rating")

# Show recommendations for user 1
userRecs_named.filter(col("userId") == 1).show(truncate=False)

# Stop Spark
spark.stop()
