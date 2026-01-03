from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.sql.functions import col

# Create Spark session
spark = SparkSession.builder.appName("MovieRecommendation").getOrCreate()
# Reduce log level for cleaner output
spark.sparkContext.setLogLevel("ERROR")

# Load ratings data
ratings = spark.read.csv("C:/SparkCourse/ml-100k/u.data", sep="\t", inferSchema=True)
ratings = ratings.withColumnRenamed("_c0", "userId") \
                 .withColumnRenamed("_c1", "movieId") \
                 .withColumnRenamed("_c2", "rating") \
                 .withColumnRenamed("_c3", "timestamp")

# Load movie titles
movies = spark.read.csv("C:/SparkCourse/ml-100k/u.item", sep="|", inferSchema=True)
movies = movies.withColumnRenamed("_c0", "movieId") \
               .withColumnRenamed("_c1", "title")

# Build ALS model
als = ALS(
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    nonnegative=True,
    implicitPrefs=False,
    coldStartStrategy="drop"
)
model = als.fit(ratings)

# Recommend top 5 movies for user 1
user_recs = model.recommendForAllUsers(5)
user1_recs = user_recs.filter(col("userId") == 1).select("userId", "recommendations")

# Join with movie titles
recommendations = user1_recs.withColumn("rec", col("recommendations")).select("userId", col("rec"))
recommendations = recommendations.selectExpr("userId", "explode(rec) as rec")
recommendations = recommendations.select("userId", col("rec.movieId"), col("rec.rating"))
recommendations = recommendations.join(movies, "movieId").select("userId", "title", "rating")

# Show results
recommendations.show(truncate=False)

spark.stop()