# from pyspark.sql import SparkSession
# from pyspark.sql import functions as func
# from pyspark.sql.types import StructType, StructField, StringType, IntegerType, LongType
# import sys

# def computeCosineSimilarity(data):
#     """
#     Compute cosine similarity between movie pairs
#     """
#     pairScores = data \
#         .withColumn("xx", func.col("rating1") * func.col("rating1")) \
#         .withColumn("yy", func.col("rating2") * func.col("rating2")) \
#         .withColumn("xy", func.col("rating1") * func.col("rating2"))

#     similarity = pairScores.groupBy("movie1", "movie2").agg(
#         func.sum("xy").alias("numerator"),
#         (func.sqrt(func.sum("xx")) * func.sqrt(func.sum("yy"))).alias("denominator"),
#         func.count("xy").alias("numPairs")
#     )

#     result = similarity.withColumn(
#         "score",
#         func.when(func.col("denominator") != 0, func.col("numerator") / func.col("denominator")).otherwise(0)
#     ).select("movie1", "movie2", "score", "numPairs")

#     return result

# def getMovieName(movieNames, movieId):
#     """
#     Get movie title by ID
#     """
#     filtered = movieNames.filter(func.col("movieID") == movieId).select("movieTitle").collect()
#     if filtered:
#         return filtered[0][0]
#     else:
#         return "Unknown Movie"

# # Initialize Spark session
# spark = SparkSession.builder.appName("MovieSimilarities").master("local[*]").getOrCreate()

# # Schema for movie names
# movieNamesSchema = StructType([
#     StructField("movieID", IntegerType(), True),
#     StructField("movieTitle", StringType(), True)
# ])

# # Schema for ratings
# moviesSchema = StructType([
#     StructField("userID", IntegerType(), True),
#     StructField("movieID", IntegerType(), True),
#     StructField("rating", IntegerType(), True),
#     StructField("timestamp", LongType(), True)
# ])

# # Load movie names
# movieNames = spark.read \
#     .option("sep", "|") \
#     .option("charset", "ISO-8859-1") \
#     .schema(movieNamesSchema) \
#     .csv("file:///SparkCourse/ml-100k/u.item")

# # Load movie ratings
# movies = spark.read \
#     .option("sep", "\t") \
#     .schema(moviesSchema) \
#     .csv("file:///SparkCourse/ml-100k/u.data")

# ratings = movies.select("userID", "movieID", "rating")

# # Self-join to create movie pairs rated by the same user
# moviePairs = ratings.alias("ratings1") \
#     .join(ratings.alias("ratings2"),
#           (func.col("ratings1.userID") == func.col("ratings2.userID")) &
#           (func.col("ratings1.movieID") < func.col("ratings2.movieID"))
#          ) \
#     .select(
#         func.col("ratings1.movieID").alias("movie1"),
#         func.col("ratings2.movieID").alias("movie2"),
#         func.col("ratings1.rating").alias("rating1"),
#         func.col("ratings2.rating").alias("rating2")
#     )

# # Compute cosine similarity
# moviePairSimilarities = computeCosineSimilarity(moviePairs).cache()

# # Set default thresholds
# scoreThreshold = 0.97
# coOccurrenceThreshold = 50

# # Get movie ID from command line or use default
# if len(sys.argv) > 1:
#     movieID = int(sys.argv[1])
# else:
#     movieID = 50  # default movie ID

# # Filter top similar movies
# filteredResults = moviePairSimilarities.filter(
#     ((func.col("movie1") == movieID) | (func.col("movie2") == movieID)) &
#     (func.col("score") > scoreThreshold) &
#     (func.col("numPairs") > coOccurrenceThreshold)
# )

# results = filteredResults.sort(func.col("score").desc()).take(10)

# print("\nTop 10 similar movies for: " + getMovieName(movieNames, movieID) + "\n")

# if results:
#     for result in results:
#         similarMovieID = result.movie1 if result.movie1 != movieID else result.movie2
#         print(f"{getMovieName(movieNames, similarMovieID)}\tscore: {result.score:.3f}\tstrength: {result.numPairs}")
# else:
#     print("No similar movies found with the given thresholds.")

# spark.stop()
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as func
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, LongType
import logging

# ======================================================================
# 1. WARNING SUPPRESSION AND LOGGING SETUP
# ======================================================================

# Setting the log level for Spark to ERROR to minimize console noise.
# This suppresses most of the INFO and WARN messages like 'WARN Shell', 'INFO SparkContext', etc.
logging.getLogger("py4j").setLevel(logging.ERROR)
logging.getLogger("pyspark").setLevel(logging.ERROR)

# You can also manually suppress the native Hadoop warning (winutils.exe) 
# by setting the HADOOP_HOME environment variable to a valid path if needed.

# ======================================================================
# 2. CORE FUNCTIONS
# ======================================================================

def compute_cosine_similarity(data):
    """
    Computes cosine similarity between movie pairs using Spark SQL DataFrame operations.
    """
    # Calculate intermediate values (xx, yy, xy)
    pair_scores = data \
        .withColumn("xx", func.col("rating1") * func.col("rating1")) \
        .withColumn("yy", func.col("rating2") * func.col("rating2")) \
        .withColumn("xy", func.col("rating1") * func.col("rating2"))

    # Group by movie pairs and aggregate sums
    similarity = pair_scores.groupBy("movie1", "movie2").agg(
        func.sum("xy").alias("numerator"),
        (func.sqrt(func.sum("xx")) * func.sqrt(func.sum("yy"))).alias("denominator"),
        func.count("xy").alias("numPairs")
    )

    # Calculate final cosine similarity score (handling division by zero)
    result = similarity.withColumn(
        "score",
        func.when(func.col("denominator") != 0, func.col("numerator") / func.col("denominator")).otherwise(0)
    ).select("movie1", "movie2", "score", "numPairs")

    return result

def get_movie_name(movie_names, movie_id):
    """
    Fetches the movie title by ID from the pre-loaded DataFrame.
    """
    # Use filter and collect to get the title, defaulting to "Unknown Movie"
    filtered = movie_names.filter(func.col("movieID") == movie_id).select("movieTitle").collect()
    if filtered:
        return filtered[0][0]
    else:
        return f"Unknown Movie ({movie_id})"

# ======================================================================
# 3. SPARK SETUP, DATA LOADING, AND EXECUTION
# ======================================================================

# Initialize Spark session
spark = SparkSession.builder.appName("MovieSimilarities").master("local[*]").getOrCreate()

# --- Define Schemas ---

movie_names_schema = StructType([
    StructField("movieID", IntegerType(), True),
    StructField("movieTitle", StringType(), True)
])

movies_schema = StructType([
    StructField("userID", IntegerType(), True),
    StructField("movieID", IntegerType(), True),
    StructField("rating", IntegerType(), True),
    StructField("timestamp", LongType(), True)
])

# --- Load DataFrames ---

# Load movie names (u.item)
movie_names = spark.read \
    .option("sep", "|") \
    .option("charset", "ISO-8859-1") \
    .schema(movie_names_schema) \
    .csv("file:///SparkCourse/ml-100k/u.item")

# Load movie ratings (u.data)
movies = spark.read \
    .option("sep", "\t") \
    .schema(movies_schema) \
    .csv("file:///SparkCourse/ml-100k/u.data")

ratings = movies.select("userID", "movieID", "rating")

# --- Processing Pipeline ---

# Self-join to create movie pairs rated by the same user
movie_pairs = ratings.alias("ratings1") \
    .join(ratings.alias("ratings2"),
          (func.col("ratings1.userID") == func.col("ratings2.userID")) &
          (func.col("ratings1.movieID") < func.col("ratings2.movieID")) # Avoids duplicates and self-pairs
          ) \
    .select(
        func.col("ratings1.movieID").alias("movie1"),
        func.col("ratings2.movieID").alias("movie2"),
        func.col("ratings1.rating").alias("rating1"),
        func.col("ratings2.rating").alias("rating2")
    )

# Compute cosine similarity and cache the result for quick filtering
movie_pair_similarities = compute_cosine_similarity(movie_pairs).cache()

# --- Filtering and Output ---

# Set default thresholds
SCORE_THRESHOLD = 0.97
CO_OCCURRENCE_THRESHOLD = 50
# Default movie ID is 50 (Star Wars: A New Hope)
MOVIE_ID = int(sys.argv[1]) if len(sys.argv) > 1 else 50 

# Filter top similar movies based on criteria
filtered_results = movie_pair_similarities.filter(
    # Movie 1 is the target OR Movie 2 is the target
    ((func.col("movie1") == MOVIE_ID) | (func.col("movie2") == MOVIE_ID)) &
    # Score must be high
    (func.col("score") > SCORE_THRESHOLD) &
    # Must have enough common ratings for statistical significance
    (func.col("numPairs") > CO_OCCURRENCE_THRESHOLD)
)

# Sort by score (descending) and take top 10
results = filtered_results.sort(func.col("score").desc()).take(10)

print(f"\nTop 10 similar movies for: {get_movie_name(movie_names, MOVIE_ID)}\n")

if results:
    for result in results:
        # Determine the ID of the similar movie (the one that isn't the target)
        similar_movie_id = result.movie1 if result.movie1 != MOVIE_ID else result.movie2
        
        print(f"{get_movie_name(movie_names, similar_movie_id).ljust(50)}score: {result.score:.3f}\tstrength: {result.numPairs}")
else:
    print("No similar movies found with the given thresholds.")

# Stop Spark session
spark.stop()