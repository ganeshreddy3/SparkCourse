from pyspark.sql import SparkSession
from pyspark.sql import functions as func
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

# Initialize Spark session
spark = SparkSession.builder.appName("MOSTPOPULARSUPERHERO").getOrCreate()

# Define schema for names file
schema = StructType([
    StructField("id", IntegerType(), True),
    StructField("name", StringType(), True)
])

# Load the superhero names
names = spark.read.schema(schema).option("sep", " ").csv(r"C:\SparkCourse\marvel-names.txt")

# Load the graph data (connections)
lines = spark.read.text(r"C:\SparkCourse\marvel-graph.txt")

# Count the number of connections for each superhero
connections = lines.withColumn("id", func.split(func.col("value"), " ")[0]) \
                   .withColumn("connections", func.size(func.split(func.col("value"), " ")) - 1) \
                   .groupBy("id") \
                   .agg(func.sum("connections").alias("connections"))

# Find the most popular superhero
mostPopular = connections.sort(func.col("connections").desc()).first()

# Get the name of the most popular superhero
mostPopularName = names.filter(func.col("id") == mostPopular[0]).select("name").first()

# Print result
print("\n" * 10 + f"{mostPopularName[0]} is the most popular superhero with {mostPopular[1]} co-appearances." + "\n" * 10)
# Stop Spark
spark.stop()
